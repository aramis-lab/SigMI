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


def _snapshot_pythonpath(
    snapshot_dir: Path,
    project_root: Path,
    current_pythonpath: str,
) -> str:
    """build a pythonpath that cannot fall back to the live repo.

    snapshot jobs should either import from the snapshot or fail because the
    snapshot is incomplete.
    """
    project_root = project_root.resolve()
    paths = [
        path
        for path in current_pythonpath.split(os.pathsep)
        if path and Path(path).resolve() != project_root
    ]
    return os.pathsep.join([str(snapshot_dir), *paths])


def start_code_snapshot_context(
    project_root: Path,
    sweep_dir: Path,
    symlink_dirs: list[str],
) -> tuple[helpers.RsyncSnapshot, Path]:
    project_root = project_root.resolve()
    snapshot_dir = (sweep_dir / "code_snapshot").resolve()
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
    os.environ["PYTHONPATH"] = _snapshot_pythonpath(
        snapshot_dir=snapshot_dir,
        project_root=project_root,
        current_pythonpath=current_pythonpath,
    )
    os.chdir(snapshot_dir)

    return snapshot_context, snapshot_dir


def end_code_snapshot_context(snapshot_context: helpers.RsyncSnapshot | None) -> None:
    if snapshot_context is not None:
        snapshot_context.__exit__(None, None, None)
