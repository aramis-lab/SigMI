import os

from utils.snapshot import _snapshot_pythonpath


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
