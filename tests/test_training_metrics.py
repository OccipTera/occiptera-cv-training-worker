from foundry_api.services.tracking_service import _QUEUE_OPERATION
from training_worker.training_metrics import parse_epoch_metrics


def test_epoch_metrics_parse():
    line = "Epoch 2/3 completed: train box 0.9454, mAP50-95 0.1762"
    assert parse_epoch_metrics(line) == {"epoch": 2, "total": 3, "boxLoss": 0.9454, "map5095": 0.1762}
    assert parse_epoch_metrics("Epoch 2/3: validation started.") is None


def test_queue_reanchor_operation_ids_carry_attempt_and_job():
    match = _QUEUE_OPERATION.fullmatch("reanchor-01M7BGCQG565395R08RG1F2XVF-job-with-dashes-1001")
    assert match.group(1) == "01M7BGCQG565395R08RG1F2XVF"
    assert match.group(2) == "job-with-dashes-1001"
    assert _QUEUE_OPERATION.fullmatch("reanchor-" + "a" * 32) is None
