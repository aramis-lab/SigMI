from hydra.core.config_search_path import SearchPathElement

from utils.hydra_callbacks import _set_main_config_search_path


class FakeSearchPath:
    def __init__(self, elements):
        self.elements = elements

    def get_path(self):
        return self.elements


class FakeRepository:
    def __init__(self):
        self.initialized_search_path = None

    def initialize_sources(self, search_path):
        self.initialized_search_path = search_path


class FakeConfigLoader:
    def __init__(self, search_path):
        self.search_path = search_path
        self.repository = FakeRepository()

    def get_search_path(self):
        return self.search_path


def test_set_main_config_search_path_repoints_loader_to_snapshot(tmp_path):
    search_path = FakeSearchPath(
        [
            SearchPathElement("hydra", "pkg://hydra.conf"),
            SearchPathElement("main", "/repo/config"),
            SearchPathElement("schema", "structured://"),
        ]
    )
    config_loader = FakeConfigLoader(search_path)
    snapshot_config_path = tmp_path / "code_snapshot" / "config"

    old_config_path = _set_main_config_search_path(
        config_loader,
        snapshot_config_path,
    )

    assert old_config_path == "/repo/config"
    assert search_path.elements[1].path == str(snapshot_config_path)
    assert config_loader.repository.initialized_search_path is search_path
