import logging
import os
import shutil
from pathlib import Path

import submitit.helpers as helpers
from omegaconf import DictConfig


log = logging.getLogger(__name__)


def _replace_with_symlink(link_path: Path, target_path: Path) -> None:
    if link_path.is_symlink() or link_path.is_file():
        link_path.unlink()
    elif link_path.is_dir():
        shutil.rmtree(link_path)

    # make sure this exists so symlink is not broken
    target_path.mkdir(parents=True, exist_ok=True)

    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(target_path, target_is_directory=True)


class CodeSnapshotCallback:
    def __init__(
        self,
        symlink_dirs: list[str],
    ) -> None:
        self.symlink_dirs = symlink_dirs
        self.snapshot_context: helpers.RsyncSnapshot | None = None

    def on_multirun_start(self, config: DictConfig, **kwargs) -> None:
        project_root = Path(config.hydra.runtime.cwd)
        snapshot_dir = Path(config.hydra.sweep.dir) / "code_snapshot"

        log.info("Creating code snapshot in %s", snapshot_dir)
        self.snapshot_context = helpers.RsyncSnapshot(
            snapshot_dir=snapshot_dir,
            root_dir=project_root,
        )
        self.snapshot_context.__enter__()

        for relative_dir in self.symlink_dirs:
            source_dir = project_root / relative_dir
            dest_dir = snapshot_dir / relative_dir
            _replace_with_symlink(dest_dir, source_dir)
            log.info("Symlinked %s -> %s", dest_dir, source_dir)

        current_pythonpath = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = (
            f"{snapshot_dir}:{current_pythonpath}"
            if current_pythonpath
            else str(snapshot_dir)
        )

        os.chdir(snapshot_dir)
        log.info("Changed launcher cwd to snapshot: %s", snapshot_dir)

    def on_multirun_end(self, config: DictConfig, **kwargs) -> None:
        if self.snapshot_context is not None:
            self.snapshot_context.__exit__(None, None, None)
            self.snapshot_context = None

    # define this to disable warnings
    def on_job_start(self, config: DictConfig, **kwargs) -> None:
        return

    # define this to disable warnings
    def on_job_end(self, config: DictConfig, **kwargs) -> None:
        return

    # define this to disable warnings
    def on_run_start(self, config: DictConfig, **kwargs) -> None:
        return

    # define this to disable warnings
    def on_run_end(self, config: DictConfig, **kwargs) -> None:
        return
