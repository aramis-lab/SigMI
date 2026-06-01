import logging
from pathlib import Path
from typing import Any

from hydra.core.global_hydra import GlobalHydra
import submitit.helpers as helpers
from omegaconf import DictConfig

from utils.snapshot import start_code_snapshot_context, end_code_snapshot_context


log = logging.getLogger(__name__)


def _set_main_config_search_path(config_loader: Any, config_path: str | Path) -> str:
    """point hydra's main config provider at a fixed config directory.

    submitit re-composes each array job from the pickled config loader, including
    after slurm requeues. this keeps that loader tied to the code snapshot.
    """
    search_path = config_loader.get_search_path()
    main_elements = [
        element for element in search_path.get_path() if element.provider == "main"
    ]
    if len(main_elements) != 1:
        raise SystemExit(
            f"expected exactly one hydra main config path, got {main_elements}"
        )
    if not hasattr(config_loader, "repository"):
        raise SystemExit("hydra config loader has no repository to reinitialize")

    old_config_path = main_elements[0].path
    main_elements[0].path = str(config_path)
    config_loader.repository.initialize_sources(search_path)

    return old_config_path


def _pin_active_hydra_config_to_snapshot(snapshot_dir: Path) -> str:
    """make the active hydra loader compose from the snapshot config."""
    config_loader = GlobalHydra.instance().config_loader()
    return _set_main_config_search_path(config_loader, snapshot_dir / "config")


class CodeSnapshotCallback:
    def __init__(
        self,
        symlink_dirs: list[str],
    ) -> None:
        self.symlink_dirs = symlink_dirs
        self.snapshot_context: helpers.RsyncSnapshot | None = None
        self.original_main_config_path: str | None = None

    def on_multirun_start(self, config: DictConfig, **kwargs) -> None:
        project_root = Path(config.project_root)
        sweep_dir = Path(config.hydra.sweep.dir)

        log.info(f"Creating code snapshot in {sweep_dir / 'code_snapshot'}")
        self.snapshot_context, snapshot_dir = start_code_snapshot_context(
            project_root=project_root,
            sweep_dir=sweep_dir,
            symlink_dirs=self.symlink_dirs,
        )
        self.original_main_config_path = _pin_active_hydra_config_to_snapshot(
            snapshot_dir
        )
        log.info(
            f"Changed Hydra main config path to snapshot: {snapshot_dir / 'config'}"
        )
        log.info(f"Changed launcher cwd to snapshot: {snapshot_dir}")

    def on_multirun_end(self, config: DictConfig, **kwargs) -> None:
        if self.original_main_config_path is not None:
            config_loader = GlobalHydra.instance().config_loader()
            _set_main_config_search_path(config_loader, self.original_main_config_path)
            self.original_main_config_path = None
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
