import os
import shutil
from pathlib import Path

import submitit.helpers as helpers


def _replace_with_symlink(link_path: Path, target_path: Path) -> None:
    if link_path.is_symlink() or link_path.is_file():
        link_path.unlink()
    elif link_path.is_dir():
        shutil.rmtree(link_path)

    target_path.mkdir(parents=True, exist_ok=True)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(target_path, target_is_directory=True)


def start_code_snapshot_context(
    project_root: Path,
    sweep_dir: Path,
    symlink_dirs: list[str],
) -> tuple[helpers.RsyncSnapshot, Path]:
    snapshot_dir = sweep_dir / "code_snapshot"
    snapshot_context = helpers.RsyncSnapshot(
        snapshot_dir=snapshot_dir,
        root_dir=project_root,
    )
    snapshot_context.__enter__()

    for relative_dir in symlink_dirs:
        source_dir = project_root / relative_dir
        dest_dir = snapshot_dir / relative_dir
        _replace_with_symlink(dest_dir, source_dir)

    current_pythonpath = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = (
        f"{snapshot_dir}:{current_pythonpath}"
        if current_pythonpath
        else str(snapshot_dir)
    )
    os.chdir(snapshot_dir)

    return snapshot_context, snapshot_dir


def end_code_snapshot_context(snapshot_context: helpers.RsyncSnapshot | None) -> None:
    if snapshot_context is not None:
        snapshot_context.__exit__(None, None, None)
