import csv

from train.csv_logging import ResumableCSVLogger


def test_resumable_csv_logger_appends_existing_metrics(tmp_path):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    metrics_path = csv_dir / "metrics.csv"
    metrics_path.write_text("step,old_metric\n1,0.5\n")

    logger = ResumableCSVLogger(save_dir=tmp_path, name="csv", version="")
    logger.log_metrics({"new_metric": 0.7}, step=2)
    logger.save()

    with metrics_path.open() as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[0]["step"] == "1"
    assert rows[0]["old_metric"] == "0.5"
    assert rows[1]["step"] == "2"
    assert rows[1]["new_metric"] == "0.7"
