from pathlib import Path

from utils.scripts.sync_wandb import build_sync_commands


def _offline_run(wandb_dir, timestamp, run_id, synced=False):
    run_dir = wandb_dir / f"offline-run-{timestamp}-{run_id}"
    run_dir.mkdir(parents=True)
    run_file = run_dir / f"run-{run_id}.wandb"
    run_file.touch()
    if synced:
        Path(f"{run_file}.synced").touch()
    return run_dir


def test_requeued_offline_segments_append_after_first_sync(tmp_path):
    first = _offline_run(tmp_path, "20260520_115726", "multirun_0")
    second = _offline_run(tmp_path, "20260521_080341", "multirun_0")

    commands = build_sync_commands(tmp_path)

    assert commands == [
        ["wandb", "sync", str(first)],
        ["wandb", "sync", "--append", str(second)],
    ]


def test_unsynced_segment_appends_when_same_run_id_was_already_synced(tmp_path):
    first = _offline_run(tmp_path, "20260520_115726", "multirun_0")
    _offline_run(tmp_path, "20260521_080341", "multirun_0", synced=True)
    other = _offline_run(tmp_path, "20260520_115726", "other_0")

    commands = build_sync_commands(tmp_path, run_id_prefix="multirun")

    assert commands == [["wandb", "sync", "--append", str(first)]]
    assert str(other) not in str(commands)
