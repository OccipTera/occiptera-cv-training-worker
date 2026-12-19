"""A stand-in external runner for the tests: standard library only, nothing from the worker or core.

Run as ``python -I stub_runner.py <request.json> <result.json> <events.jsonl>`` (runner protocol v1). It checks
the COCO layout the handler staged, writes three epochs of events, a metrics-series document, the documents
manifest, a 1 KB weights file and the result. The request field ``stub_mode`` (a test adds it) picks a failure:
``crash``, ``hang``, ``weights-outside``, ``oversize-line``; ``dump-env`` writes its environment to ``env.json``.
"""

import glob
import json
import os
import sys
import time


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
    if mode == "crash":
        sys.stderr.write("stub runner crashed\n")
        return 3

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
    with open(weights, "wb") as stream:
        stream.write(b"w" * 1024)
    with open(os.path.join(out_dir, "metrics-series.json"), "w", encoding="utf-8") as stream:
        json.dump({"type": "metrics-series", "version": 1, "epochs": epochs, "final": {"map5095": 0.5}, "bestEpoch": 3}, stream)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as stream:
        json.dump({"documents": [{"type": "metrics-series", "file": "metrics-series.json"}]}, stream)
    reported = os.path.abspath(request_file) if mode == "weights-outside" else weights
    finish("completed", bestWeightsFile=reported, metrics={"map5095": 0.5})
    return 0


if __name__ == "__main__":
    sys.exit(main())
