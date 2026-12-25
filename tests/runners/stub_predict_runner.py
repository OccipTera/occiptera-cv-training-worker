"""A stand-in predict runner for the handler tests: standard library only, nothing from the worker or core.

Run as ``python -I stub_predict_runner.py <request.json> <result.json> <events.jsonl>``. It writes one line per picture that finds
one box of class 0 where the test's labels have it (centre 0.5, 0.5, size 0.4 x 0.4), plus ``names.json`` and a completed result.
The request field ``stub_mode`` (a test adds it) picks what it leaves behind instead: ``failed``, ``crash``, ``sleep`` (never ends),
``grow`` (fills model-out/), ``missing-line``, ``repeated-line``, ``unknown-image``, ``permuted-names``, ``other-names``, ``extra-name``,
``miss-first`` (no box on the first picture: a miss), ``bad-class``, ``bad-box``, ``nan``, ``other-size``, ``too-many``, ``symlink``, ``hardlink``, ``no-names``, ``big-line`` and ``empty``.
"""

import json
import os
import struct
import sys
import time


def picture_size(path):
    """Width and height of a JPEG, read from its header (so the stub needs no image library)."""
    with open(path, "rb") as stream:
        data = stream.read()
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return width, height
        i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    raise SystemExit(4)


def line(name, folder, detections=None, **changes):
    width, height = picture_size(os.path.join(folder, name))
    found = [{"classId": 0, "confidence": 0.9, "box": [0.3, 0.3, 0.7, 0.7]}] if detections is None else detections
    record = {"image": name, "width": width, "height": height, "detections": found}
    record.update(changes)
    return record


def main(argv):
    request_path, result_path, events_path = argv[1:4]
    with open(request_path, encoding="utf-8") as stream:
        request = json.load(stream)
    mode = request.get("stub_mode", "ok")
    out, folder, images = request["model_dir"], request["image_dir"], request["images"]
    with open(events_path, "a", encoding="utf-8") as events:
        events.write(json.dumps({"level": "info", "message": "predicting", "percent": 50.0}) + "\n")
    if mode == "crash":
        raise SystemExit(3)
    if mode == "sleep":
        time.sleep(600)
    if mode == "grow":
        with open(os.path.join(out, "filler.bin"), "wb") as filler:
            filler.truncate(5 * 1024)
        time.sleep(600)
    names = ["car"]
    if mode == "permuted-names":
        names = ["clip", "car"]
    elif mode == "other-names":
        names = ["truck"]
    elif mode == "extra-name":
        names = ["car", "clip"]
    if mode != "no-names":
        with open(os.path.join(out, "names.json"), "w", encoding="utf-8") as stream:
            json.dump({"names": names}, stream)
    lines = [line(name, folder) for name in images]
    if mode == "missing-line":
        lines = lines[:-1]
    elif mode == "repeated-line":
        lines = [*lines[:-1], lines[0]]
    elif mode == "unknown-image":
        lines[0]["image"] = "999999.jpg"
    elif mode == "miss-first":
        lines[0]["detections"] = []
    elif mode == "bad-class":
        lines[0]["detections"][0]["classId"] = 7
    elif mode == "bad-box":
        lines[0]["detections"][0]["box"] = [0.8, 0.3, 0.2, 0.7]
    elif mode == "other-size":
        lines[0]["width"] += 1
    elif mode == "too-many":
        lines[0]["detections"] = [{"classId": 0, "confidence": 0.5, "box": [0.1, 0.1, 0.2, 0.2]}] * 101
    elif mode == "empty":
        lines = []
    body = "\n".join(json.dumps(record) for record in lines) + ("\n" if lines else "")
    if mode == "nan":
        body = body.replace('"confidence": 0.9', '"confidence": NaN', 1)
    elif mode == "big-line":
        body = json.dumps(line(images[0], folder, detections=[], padding="x" * 70000)) + "\n" + body
    target = os.path.join(out, "predictions.jsonl")
    if mode == "symlink":
        real = os.path.join(os.path.dirname(out), "outside.jsonl")
        with open(real, "w", encoding="utf-8") as stream:
            stream.write(body)
        os.symlink(real, target)
    elif mode == "hardlink":
        first = os.path.join(out, "first.jsonl")
        with open(first, "w", encoding="utf-8") as stream:
            stream.write(body)
        os.link(first, target)
    else:
        with open(target, "w", encoding="utf-8") as stream:
            stream.write(body)
    document = {"status": "completed", "metrics": {"classCount": 1, "images": len(images)}, "device": "cpu"}
    if mode == "failed":
        document = {"status": "failed", "error": "boom"}
    with open(result_path, "w", encoding="utf-8") as stream:
        json.dump(document, stream)


if __name__ == "__main__":
    main(sys.argv)
