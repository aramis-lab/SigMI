from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from data.dataset import ensure_metadata


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "dataset,filename,counts",
    [
        ("lumir", "lumir", (12, 24)),
        ("learn2reg-abdomen-mrct-2021", "abdomen", (4, 4)),
        ("curious2018", "resect", (8, 14)),
        ("trusted", "trusted", (12, 47)),
    ],
)
def test_published_metadata_loads_with_existing_loader(dataset, filename, counts):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        cfg = compose(
            config_name="pipeline",
            overrides=[f"project_root={ROOT}", "run.name=test", f"data@eval.registration.data={dataset}"],
        )
    data_cfg = cfg.eval.registration.data
    assert Path(data_cfg.metadata.file) == ROOT / "eval/registration/splits" / f"{filename}.json"
    metadata = ensure_metadata(data_cfg, seed=42)
    pairs = metadata["registration_pairs"]
    assert pairs["train"] == []
    assert (len(pairs["val"]), len(pairs["test"])) == counts
    ids = [row["sample_id"] for rows in pairs.values() for row in rows]
    assert len(ids) == len(set(ids))
    for rows in pairs.values():
        for row in rows:
            assert not Path(row["fixed_relfile"]).is_absolute()
            assert not Path(row["moving_relfile"]).is_absolute()
