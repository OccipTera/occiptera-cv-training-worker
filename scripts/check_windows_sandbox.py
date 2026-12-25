"""Check the Windows runner sandbox (#310) on a real connector machine: GPU, network, and a sibling run.

Run it by ``check-windows-sandbox.ps1`` (next to this file), which starts it as the connector's service account with the
capability ``cvfoundryTrainingRunner`` granted on the bundle layers. It uses the same code as the worker (``training_worker.sandbox``):
one AppContainer per run, no network capability, a job object. Everything it starts is the bundle's own python.

What it prints (between the PASTE lines the wrapper adds): for each GPU, the CUDA sum computed inside the sandbox (expect 8.0); for a
TCP connection to a listener on 127.0.0.1 and to a public address, whether it was refused; for a file in a sibling run's folders and
in the service's own data folder, whether the read was refused. The exit code is 0 when every expectation holds.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
from pathlib import Path

GPU_SCRIPT = """
import sys, torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
count = torch.cuda.device_count()
print("devices", count)
for index in range(count):
    name = torch.cuda.get_device_name(index)
    capability = ".".join(map(str, torch.cuda.get_device_capability(index)))
    total = (torch.ones(4, device=f"cuda:{index}") * 2).sum().item()
    print(f"device {index} {name} cc {capability} sum {total}")
"""

PROBE_SCRIPT = """
import json, socket, sys
spec = json.load(open(sys.argv[1]))
found = {}
for name, action in spec.items():
    try:
        if action["kind"] == "read":
            open(action["path"], "rb").read(1)
        elif action["kind"] == "tcp":
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(3)
                sock.connect((action["host"], action["port"]))
        found[name] = "ok"
    except OSError as exc:
        found[name] = getattr(exc, "winerror", None) and f"WIN{exc.winerror}" or type(exc).__name__
json.dump(found, open(sys.argv[2], "w"))
"""


def load_sandbox(worker_source: Path):
    """Import ``training_worker.sandbox`` without running ``training_worker/__init__.py``.

    The package's ``__init__`` imports ``cvf_core``, which the bundle ships only inside its encrypted code layer, so it is not in the
    base or role layer and not on this machine's path. The sandbox modules need nothing of it (only the standard library), so a bare
    parent package is registered instead of running the real one.
    """
    import types

    package = types.ModuleType("training_worker")
    package.__path__ = [str(worker_source / "training_worker")]
    sys.modules["training_worker"] = package
    from training_worker import sandbox

    return sandbox


def run_in_sandbox(sandbox, name: str, files: dict[str, str], argv_for, env, work: Path, timeout: int):
    """Prepare a run's container, write ``files`` into its runner folder, start ``argv_for(runner_dir)`` in it and wait.

    Returns (exit code, the runner's output, the runner folder).
    """
    run_dir = work / name
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "runner" / "tmp").mkdir(parents=True)
    runner_dir = run_dir / "runner"
    boundary = sandbox.prepare_run(name, run_dir / "data", runner_dir)
    for file_name, text in files.items():
        (runner_dir / file_name).write_text(text)  # made after the grant, so it carries the run's access
    process = None
    output = (run_dir / "output.txt").open("wb")
    try:
        runner_env = {**env, "TEMP": str(runner_dir / "tmp"), "TMP": str(runner_dir / "tmp")}
        process = sandbox.start(sandbox.SandboxPolicy(), argv_for(runner_dir), runner_env, runner_dir, output=output, run=boundary)
        code = process.wait(timeout)
    finally:
        if process is not None:
            process.stop()
        output.close()
        boundary.close()
    return code, (run_dir / "output.txt").read_text(errors="replace"), runner_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-source", required=True, help="the training worker checkout (the folder that holds training_worker/)")
    parser.add_argument("--base-layer", required=True)
    parser.add_argument("--role-layer", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--code-layer", help="the bundle's code layer folder (encrypted): a sandboxed runner must not be able to read it")
    args = parser.parse_args()
    sandbox = load_sandbox(Path(args.worker_source))

    work = Path(args.work)
    runs = work / "runs"
    shutil.rmtree(runs, ignore_errors=True)
    runs.mkdir()
    base, role = Path(args.base_layer), Path(args.role_layer)
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    python = str(base / "python" / "python.exe")
    env = {
        "SYSTEMROOT": system_root, "windir": system_root, "PATH": f"{system_root}\\System32;{system_root};{base / 'python'}",
        "PYTHONPATH": str(role / "site-packages"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
    }
    ok = True
    status = sandbox.available()
    print(status.line())
    ok = ok and status.available

    print("--- GPU inside the sandbox")
    code, text, _ = run_in_sandbox(sandbox, "gpu", {"gpu.py": GPU_SCRIPT}, lambda r: [python, "-u", str(r / "gpu.py")], env, runs, 900)
    print(text.strip()[-1500:])
    sums = [line for line in text.splitlines() if line.startswith("device ") and line.endswith("sum 8.0")]
    count = next((int(line.split()[1]) for line in text.splitlines() if line.startswith("devices ")), 0)
    print(f"exit code {code}; {len(sums)} of {count} devices printed 8.0")
    ok = ok and code == 0 and count > 0 and len(sums) == count

    print("--- the predict runner (#264) from the role layer (the CUDA check is the section above)")
    predict_script = role / "site-packages" / "cvf_runners" / "predict" / "run_predict.py"
    if not predict_script.is_file():
        print(f"missing: {predict_script}")
        ok = False
    else:
        # the runner's own self-check imports Ultralytics, torch, OpenCV, numpy and Pillow from the role layer, in the same sandbox and
        # grants as the GPU run above (which proves CUDA); nothing new is granted for it.
        code, text, _ = run_in_sandbox(sandbox, "predict", {}, lambda r: [python, "-I", str(predict_script), "--self-check"], env, runs, 900)
        print(text.strip()[-800:])
        print(f"exit code {code}")
        ok = ok and code == 0 and '"ultralytics"' in text

    print("--- network, a sibling run and a folder like the service's data folder")
    sibling_dir = runs / "sibling"
    (sibling_dir / "data").mkdir(parents=True)
    (sibling_dir / "runner").mkdir()
    sibling = sandbox.prepare_run("sibling-run", sibling_dir / "data", sibling_dir / "runner")
    (sibling_dir / "data" / "secret.txt").write_text("another run's data")
    (work / "service-only.txt").write_text("only the service account may read this")  # the work folder is granted to the service only
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    listener.settimeout(0.5)
    spec = {
        "loopback": {"kind": "tcp", "host": "127.0.0.1", "port": listener.getsockname()[1]},
        "public": {"kind": "tcp", "host": "1.1.1.1", "port": 443},
        "sibling_run_file": {"kind": "read", "path": str(sibling_dir / "data" / "secret.txt")},
        "service_only_file": {"kind": "read", "path": str(work / "service-only.txt")},
    }
    if args.code_layer:
        code_files = sorted(p for p in Path(args.code_layer).rglob("*") if p.is_file())
        if code_files:
            spec["code_layer_file"] = {"kind": "read", "path": str(code_files[0])}
    try:
        code, text, runner_dir = run_in_sandbox(
            sandbox, "probe", {"probe.py": PROBE_SCRIPT, "spec.json": json.dumps(spec)},
            lambda r: [python, "-I", str(r / "probe.py"), str(r / "spec.json"), str(r / "out.json")], env, runs, 120,
        )
        found = json.loads((runner_dir / "out.json").read_text())
        try:
            listener.accept()
            reached = True
        except OSError:
            reached = False
    finally:
        listener.close()
        sibling.close()
    print(json.dumps(found, indent=2))
    print(f"the listener on this computer was reached: {reached}")
    ok = ok and not reached and all(value != "ok" for value in found.values())
    print("RESULT: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
