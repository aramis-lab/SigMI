import argparse
import subprocess
from collections import defaultdict
from pathlib import Path


def _run_file(run_dir):
    run_files = list(run_dir.glob("run-*.wandb"))
    assert len(run_files) == 1, f"Expected exactly one wandb run file in {run_dir}"
    return run_files[0]


def _run_id(run_file):
    prefix = "run-"
    suffix = ".wandb"
    assert run_file.name.startswith(prefix), "wandb run file must start with run-"
    assert run_file.name.endswith(suffix), "wandb run file must end with .wandb"
    return run_file.name[len(prefix) : -len(suffix)]


def _offline_run_dirs(wandb_dir, run_id_prefix):
    run_dirs = sorted(wandb_dir.glob("offline-run-*"))
    if run_id_prefix is None:
        return run_dirs
    return [
        run_dir
        for run_dir in run_dirs
        if _run_id(_run_file(run_dir)).startswith(run_id_prefix)
    ]


def _sync_command(run_dir, append):
    command = ["wandb", "sync"]
    if append:
        command.append("--append")
    command.append(str(run_dir))
    return command


def build_sync_commands(wandb_dir, run_id_prefix=None):
    """build offline sync commands that keep requeued segments together.

    wandb offline requeues keep one local segment per run attempt. sorted
    segments with the same run id are synced as one server-side run here.
    """
    grouped_run_dirs = defaultdict(list)
    for run_dir in _offline_run_dirs(wandb_dir, run_id_prefix):
        run_file = _run_file(run_dir)
        grouped_run_dirs[_run_id(run_file)].append((run_dir, run_file))

    commands = []
    for run_id in sorted(grouped_run_dirs):
        segments = grouped_run_dirs[run_id]
        has_synced_segment = any(
            run_file.with_suffix(f"{run_file.suffix}.synced").exists()
            for _, run_file in segments
        )
        append = has_synced_segment
        for run_dir, run_file in segments:
            if run_file.with_suffix(f"{run_file.suffix}.synced").exists():
                append = True
                continue
            commands.append(_sync_command(run_dir, append=append))
            append = True
    return commands


def _parse_args():
    parser = argparse.ArgumentParser(
        description="sync offline wandb runs and append requeued run segments"
    )
    parser.add_argument("--wandb-dir", type=Path, default=Path("wandb"))
    parser.add_argument(
        "--run-id-prefix",
        help="only sync wandb run ids starting with this string",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print wandb sync commands without running them",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    commands = build_sync_commands(
        wandb_dir=args.wandb_dir,
        run_id_prefix=args.run_id_prefix,
    )
    for command in commands:
        print(" ".join(command))
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
