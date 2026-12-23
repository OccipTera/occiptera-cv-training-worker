"""A stand-in export runner for the handler tests: standard library only, nothing from the worker or core.

Run as ``python -I stub_export_runner.py <request.json> <result.json> <events.jsonl>``. It writes a small file as ``model.onnx``
and a result that says the parity passed. The request field ``stub_mode`` (a test adds it) picks what it leaves behind instead:
``failed``, ``no-model``, ``symlink``, ``hardlink``, ``folder``, ``big`` (a file over the test's size cap), ``not-passed``, ``tampered``
(parity failed, as for an ONNX with one changed initializer), ``nan`` (a NaN where the difference should be), ``huge-diff``, ``extra-key``,
``other-format``, ``other-size``, ``bad-version``, ``more-images``, ``claims-stored`` (stored pictures that were never staged), ``other-tolerance``, ``sleep`` (never ends), ``grow`` (fills model-out/),
``crash`` and ``exit-1``. ``dump`` also records the request and its own environment in ``seen.json``.
"""

import json
import os
import sys
import time

MODEL = b"\x08\x08stub onnx bytes" * 8


def result(request, **changes):
    stored = len(request["samples"])
    parity = {
        "passed": True, "images": stored or 8, "source": "stored" if stored else "generated",
        "maxAbsDiff": 0.0004, "rtol": 0.001, "atol": 0.001,
    }
    export = {
        "format": "onnx", "opset": 18, "imageSize": request["image_size"], "parity": parity,
        "frameworkVersions": {"ultralytics": "8.4.175", "torch": "2.13.0+cpu", "onnx": "1.19.0", "onnxruntime": "1.23.0"},
    }
    for key, value in changes.items():
        if key == "parity":
            parity.update(value)
        else:
            export[key] = value
    return {"status": "completed", "bestWeightsFile": "model.onnx", "metrics": {}, "export": export}


def main(argv):
    request_path, result_path, events_path = argv[1:4]
    with open(request_path, encoding="utf-8") as stream:
        request = json.load(stream)
    mode = request.get("stub_mode", "ok")
    out = request["model_dir"]
    with open(events_path, "a", encoding="utf-8") as events:
        events.write(json.dumps({"level": "info", "message": "converting", "percent": 5.0}) + "\n")
    if mode == "crash":
        raise SystemExit(3)
    if mode == "sleep":
        time.sleep(600)
    model = os.path.join(out, "model.onnx")
    if mode == "grow":
        with open(os.path.join(out, "filler.bin"), "wb") as filler:
            filler.truncate(5 * 1024)
        time.sleep(600)
    if mode == "symlink":
        target = os.path.join(os.path.dirname(out), "outside.onnx")
        with open(target, "wb") as stream:
            stream.write(MODEL)
        os.symlink(target, model)
    elif mode == "hardlink":
        first = os.path.join(out, "first.onnx")
        with open(first, "wb") as stream:
            stream.write(MODEL)
        os.link(first, model)
    elif mode == "folder":
        os.mkdir(model)
    elif mode == "big":
        with open(model, "wb") as stream:
            stream.truncate(4096)
    elif mode != "no-model":
        with open(model, "wb") as stream:
            stream.write(MODEL)
    document = result(request)
    if mode in ("not-passed", "tampered"):
        document = result(request, parity={"passed": False, "maxAbsDiff": 0.5})
    elif mode == "nan":
        document = result(request, parity={"maxAbsDiff": "NaN"})
    elif mode == "huge-diff":
        document = result(request, parity={"maxAbsDiff": 1e9})
    elif mode == "extra-key":
        document["export"]["note"] = "extra"
    elif mode == "other-format":
        document = result(request, format="tflite")
    elif mode == "other-size":
        document = result(request, imageSize=request["image_size"] * 2)
    elif mode == "bad-version":
        document["export"]["frameworkVersions"]["torch"] = "2.13.0; rm -rf /"
    elif mode == "claims-stored":
        document = result(request, parity={"images": 3, "source": "stored"})
    elif mode == "more-images":
        document = result(request, parity={"images": 9})
    elif mode == "other-tolerance":
        document = result(request, parity={"rtol": 0.5})
    elif mode == "failed":
        document = {"status": "failed", "error": "C:\\secret\\path leaked"}
    if mode == "nan-literal":
        text = json.dumps(document).replace('"maxAbsDiff": 0.0004', '"maxAbsDiff": NaN')
        with open(result_path, "w", encoding="utf-8") as stream:
            stream.write(text)
    else:
        with open(result_path, "w", encoding="utf-8") as stream:
            json.dump(document, stream)
    if mode == "dump":
        with open(os.path.join(out, "seen.json"), "w", encoding="utf-8") as stream:
            json.dump({"request": request, "env": dict(os.environ)}, stream)
    return 1 if mode == "exit-1" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
