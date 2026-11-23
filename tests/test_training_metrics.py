from training_worker.training_metrics import parse_epoch_metrics


def test_epoch_metrics_parse():
    line = "Epoch 2/3 completed: train box 0.9454, mAP50-95 0.1762"
    assert parse_epoch_metrics(line) == {"epoch": 2, "total": 3, "boxLoss": 0.9454, "map5095": 0.1762}
    assert parse_epoch_metrics("Epoch 2/3: validation started.") is None
