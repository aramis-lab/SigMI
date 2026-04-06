import logging
from pathlib import Path

import submitit.helpers as helpers
from omegaconf import DictConfig

from utils.snapshot import start_code_snapshot_context, end_code_snapshot_context


log = logging.getLogger(__name__)


class CodeSnapshotCallback:
    def __init__(
        self,
        symlink_dirs: list[str],
    ) -> None:
        self.symlink_dirs = symlink_dirs
        self.snapshot_context: helpers.RsyncSnapshot | None = None

    def on_multirun_start(self, config: DictConfig, **kwargs) -> None:
        project_root = Path(config.project_root)
        sweep_dir = Path(config.hydra.sweep.dir)

        log.info(f"Creating code snapshot in {sweep_dir / 'code_snapshot'}")
        self.snapshot_context, snapshot_dir = start_code_snapshot_context(
            project_root=project_root,
            sweep_dir=sweep_dir,
            symlink_dirs=self.symlink_dirs,
        )
        log.info(f"Changed launcher cwd to snapshot: {snapshot_dir}")

    def on_multirun_end(self, config: DictConfig, **kwargs) -> None:
        end_code_snapshot_context(self.snapshot_context)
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
