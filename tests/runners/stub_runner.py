"""A stand-in external runner for the tests: standard library only, nothing from the worker or core.

Run as ``python -I stub_runner.py <request.json> <result.json> <events.jsonl>`` (runner protocol v1). It checks
the COCO layout the handler staged, writes three epochs of events, a metrics-series document, the documents
manifest, a 1 KB weights file and the result. The request field ``stub_mode`` (a test adds it) picks a failure:
``crash``, ``hang``, ``weights-outside``, ``oversize-line``, ``non-zip-weights``, ``huge-weights``; ``dump-env`` writes its environment to ``env.json``.
``plant-best``, ``plant-model-out``, ``plant-events`` and ``plant-result`` replace a file or folder the worker reads with a link to
``stub_link`` (a test passes it; they only work where nothing confines the stub). ``probe`` is the hostile mode: it tries each action in the request's ``stub_probe`` (see ``run_probe``), records what the
operating system answered in ``probe.json`` beside the weights, and then finishes as a normal run.
"""

import glob
import json
import os
import sys
import time


def _errno_name(exc):
    import errno

    if getattr(exc, "winerror", None):  # Windows: the Win32 or Winsock error, e.g. 10013 (WSAEACCES) or 5 (access denied)
        return f"WIN{exc.winerror}"
    return errno.errorcode.get(exc.errno, str(exc.errno)) if exc.errno else type(exc).__name__


def run_probe(spec, out_dir):
    """Try each action of ``spec`` ({name: {"kind": ..., ...}}) and write {name: "ok" | an errno name} to probe.json."""
    import ctypes
    import socket

    results = {}
    for name, action in spec.items():
        kind = action["kind"]
        try:
            if kind == "read":
                with open(action["path"], "rb") as handle:
                    handle.read(1)
            elif kind == "write":
                with open(action["path"], "wb") as handle:
                    handle.write(b"x")
            elif kind == "tcp":
                family = socket.AF_INET6 if action.get("v6") else socket.AF_INET
                with socket.socket(family, socket.SOCK_STREAM) as sock:
                    sock.settimeout(1)
                    sock.connect((action.get("host") or ("::1" if action.get("v6") else "127.0.0.1"), action.get("port", 9)))
            elif kind == "socket":
                socket.socket(action["family"], action["type"]).close()
            elif kind == "symlink":
                os.symlink(action["target"], action["path"])
            elif kind == "rename":
                os.rename(action["path"], action["to"])
            elif kind == "unlink":
                os.remove(action["path"])
            elif kind == "mkdir":
                os.mkdir(action["path"], action["mode"])
            elif kind == "link":
                os.link(action["path"], action["to"])
            elif kind == "chmod":
                os.chmod(action["path"], action["mode"])
            elif kind == "copy2":
                import shutil

                shutil.copy2(action["path"], action["to"])
            elif kind == "tar":
                import tarfile

                with tarfile.open(action["to"] + ".tar", "w") as archive:
                    archive.add(action["path"], arcname="member.bin")
                with tarfile.open(action["to"] + ".tar") as archive:
                    archive.extractall(action["to"])
            elif kind == "openprocess":  # Windows: open another process (the worker) to read its memory
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.OpenProcess.restype = ctypes.c_void_p
                handle = kernel32.OpenProcess(0x0410, False, action["pid"])  # QUERY_INFORMATION | VM_READ
                if not handle:
                    raise ctypes.WinError(ctypes.get_last_error())
                kernel32.CloseHandle(ctypes.c_void_p(handle))
            elif kind == "setsid":
                os.setsid()
            elif kind == "background":  # leaves a child running after the stub exits
                import subprocess

                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
                results[name] = f"ok:{child.pid}"
                continue
            elif kind == "fds":
                fds = sorted(int(entry) for entry in os.listdir("/proc/self/fd"))
                results[name] = "ok:" + json.dumps({"fds": fds, "stdin": os.readlink("/proc/self/fd/0")})
                continue
            elif kind == "io_uring":
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.syscall(425, 4, ctypes.create_string_buffer(120)) < 0:
                    raise OSError(ctypes.get_errno(), "io_uring_setup")
            else:
                raise ValueError(kind)
            results[name] = "ok"
        except OSError as exc:
            results[name] = _errno_name(exc)
    with open(os.path.join(out_dir, "probe.json"), "w", encoding="utf-8") as stream:
        json.dump(results, stream)


def run_classify(request, out_dir, data_dir, event, finish):
    """A classification run: counts the pictures it was handed, writes a crop-summary of its own (the worker must not publish it) and the weights."""
    import pickle
    import zipfile
    from collections import OrderedDict

    seen = {split: sorted(glob.glob(os.path.join(data_dir, split, "*", "*.jpg"))) for split in ("train", "val")}
    with open(os.path.join(out_dir, "seen.json"), "w", encoding="utf-8") as stream:
        json.dump({
            "train": len(seen["train"]), "val": len(seen["val"]), "classNames": request["class_names"], "images": request["images"],
            "keys": sorted(request), "baseWeights": request.get("base_weights"),
        }, stream)
    if not seen["train"] or not seen["val"]:
        finish("failed", error="the class folders are empty")
        return 1
    event(message="Epoch 1/1 completed", curated=True, percent=100.0)
    own = {
        "type": "crop-summary", "version": 1, "classes": ["written by the runner"], "padding": 0.4, "shape": "square", "minSide": 1,
        "maxPerObject": 1, "splitBy": "object", "perClass": [], "skipped": {"tooSmall": 0, "degenerate": 0, "noObject": 0}, "thinned": 0,
        "classesWithoutValidation": [],
    }
    with open(os.path.join(out_dir, "crop-summary.json"), "w", encoding="utf-8") as stream:
        json.dump(own, stream)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as stream:
        json.dump({"documents": [{"type": "crop-summary", "file": "crop-summary.json"}]}, stream)
    weights = os.path.join(out_dir, "best.pth")
    with zipfile.ZipFile(weights, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(OrderedDict(arch="stub", class_names=request["class_names"]), protocol=2))
    finish("completed", bestWeightsFile=weights, metrics={})
    return 0


def main() -> int:
    request_file, result_file, events_file = sys.argv[1:4]
    with open(request_file, encoding="utf-8") as stream:
        request = json.load(stream)
    mode = request.get("stub_mode", "normal")
    out_dir = request["local_model_dir"]
    data_dir = request["local_data_dir"]
    os.makedirs(out_dir, exist_ok=True)

    def event(**record):
        record.setdefault("timestamp", "2026-01-01T00:00:00Z")
        record.setdefault("level", "info")
        with open(events_file, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    def finish(status, **extra):
        with open(result_file, "w", encoding="utf-8") as stream:
            json.dump({"status": status, **extra}, stream)

    if mode == "dump-env":
        with open(os.path.join(out_dir, "env.json"), "w", encoding="utf-8") as stream:
            json.dump(dict(os.environ), stream)
    if mode == "plant-events":
        os.remove(events_file)
        os.symlink(request["stub_link"], events_file)
    if mode == "probe":
        run_probe(request["stub_probe"], out_dir)
    if mode == "crash":
        sys.stderr.write("stub runner crashed\n")
        return 3

    if request.get("layout") == "classification-folders":
        return run_classify(request, out_dir, data_dir, event, finish)

    annotations = os.path.join(data_dir, "annotations", "instances_train.json")
    images = glob.glob(os.path.join(data_dir, "images", "train", "*.jpg"))
    if not os.path.isfile(annotations) or not images:
        finish("failed", error="the COCO layout is incomplete")
        return 1
    if request.get("base_weights") and not os.path.isfile(request["base_weights"]):
        finish("failed", error="the base weights are missing")
        return 1

    if mode == "oversize-line":
        event(message="x" * (70 * 1024))
    epochs = []
    for number in (1, 2, 3):
        metrics = {
            "trainBoxLoss": 1.0 / number, "valBoxLoss": 1.2 / number, "precision": 0.5 + number / 10,
            "recall": 0.4 + number / 10, "map50": 0.3 + number / 10, "map5095": 0.2 + number / 10,
        }
        epochs.append({"epoch": number, **metrics})
        event(message=f"Epoch {number}/3 completed", curated=True, percent=100.0 * number / 3,
              epochMetrics={"epoch": number, **metrics, "madeUpMetric": 1.0})
        if mode == "hang" and number == 1:
            time.sleep(3600)

    weights = os.path.join(out_dir, "best.pt")
    if mode == "non-zip-weights":
        with open(weights, "wb") as stream:
            stream.write(b"w" * 1024)
    else:
        # A zip holding a plain pickle, as torch.save writes: the worker refuses weights that are not a safe zip checkpoint.
        import pickle
        import zipfile
        from collections import OrderedDict

        with zipfile.ZipFile(weights, "w") as archive:
            archive.writestr("archive/data.pkl", pickle.dumps(OrderedDict(w=[1.0, 2.0]), protocol=2))
        if mode == "huge-weights":
            with open(weights, "r+b") as stream:
                stream.truncate(2 * 1024 ** 3)  # a sparse file over the 1 GiB limit
    with open(os.path.join(out_dir, "metrics-series.json"), "w", encoding="utf-8") as stream:
        json.dump({"type": "metrics-series", "version": 1, "epochs": epochs, "final": {"map5095": 0.5}, "bestEpoch": 3}, stream)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as stream:
        json.dump({"documents": [{"type": "metrics-series", "file": "metrics-series.json"}]}, stream)
    reported = os.path.abspath(request_file) if mode == "weights-outside" else weights
    if mode == "plant-best":
        os.remove(weights)
        os.symlink(request["stub_link"], weights)
    if mode == "plant-model-out":
        import shutil

        shutil.rmtree(out_dir)
        os.symlink(request["stub_link"], out_dir)  # a folder that holds a best.pt of its own
    if mode == "plant-result":
        finish("completed", bestWeightsFile=reported, metrics={"map5095": 0.5})
        real = result_file + ".real"
        os.replace(result_file, real)
        os.symlink(real, result_file)
        return 0
    finish("completed", bestWeightsFile=reported, metrics={"map5095": 0.5})
    return 0


if __name__ == "__main__":
    sys.exit(main())
