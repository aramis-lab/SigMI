import os
from pathlib import Path

import utils.snapshot as snapshot
from utils.snapshot import _snapshot_pythonpath, start_code_snapshot_context


class FakeRsyncSnapshot:
    def __init__(self, snapshot_dir, root_dir):
        self.snapshot_dir = snapshot_dir
        self.root_dir = root_dir

    def __enter__(self):
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        return self


def test_snapshot_pythonpath_removes_live_project_root(tmp_path):
    project_root = tmp_path / "repo"
    snapshot_dir = tmp_path / "run" / "code_snapshot"
    external_path = tmp_path / "external"
    project_root.mkdir()
    snapshot_dir.mkdir(parents=True)
    external_path.mkdir()
    current_pythonpath = os.pathsep.join([str(project_root), str(external_path)])

    pythonpath = _snapshot_pythonpath(
        snapshot_dir=snapshot_dir,
        project_root=project_root,
        current_pythonpath=current_pythonpath,
    )

    assert pythonpath.split(os.pathsep) == [str(snapshot_dir), str(external_path)]


def test_start_code_snapshot_context_resolves_relative_sweep_dir(
    tmp_path,
    monkeypatch,
):
    project_root = tmp_path / "repo"
    project_root.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(snapshot.helpers, "RsyncSnapshot", FakeRsyncSnapshot)

    _, snapshot_dir = start_code_snapshot_context(
        project_root=project_root,
        sweep_dir=Path("outputs_multirun/example"),
        symlink_dirs=[],
    )

    assert snapshot_dir == tmp_path / "outputs_multirun" / "example" / "code_snapshot"
    assert snapshot_dir.is_absolute()
    assert os.environ["PYTHONPATH"].split(os.pathsep)[0] == str(snapshot_dir)
