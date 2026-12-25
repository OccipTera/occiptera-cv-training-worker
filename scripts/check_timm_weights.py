"""Load check of the timm base weights through the timm runner's own load path: ``check_timm_weights.py <runner folder> <weights folder>``.

Each ``*.safetensors`` file in the weights folder is loaded as the runner loads it at run time (``build_model`` with the local file, two classes, CPU) and one
picture-sized tensor is passed through the model. Any file the runner does not know, or that does not load, fails the image build.
"""

from __future__ import annotations

import sys
from pathlib import Path


def check(runner_dir: Path, weights_dir: Path) -> int:
    sys.path.insert(0, str(runner_dir))
    import run_timm

    run_timm.prepare_environment(runner_dir)
    import torch

    files = sorted(weights_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no *.safetensors files in {weights_dir}")
    for path in files:
        arch = run_timm.ARCH_BY_WEIGHTS.get(path.name)
        if arch is None:
            raise SystemExit(f"{path.name} is not one of the timm models the runner trains")
        run_timm.check_weights_header(path)
        model = run_timm.build_model(arch, 2, 224, path).eval()
        with torch.no_grad():
            shape = tuple(model(torch.zeros(1, 3, 224, 224)).shape)
        if shape != (1, 2):
            raise SystemExit(f"{path.name}: the output is {shape}, not (1, 2)")
        print(f"{path.name}: loads as {arch} with custom_load False, output {shape}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_timm_weights.py <runner folder> <weights folder>")
    sys.exit(check(Path(sys.argv[1]), Path(sys.argv[2])))
