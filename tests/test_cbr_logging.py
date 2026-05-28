from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from eval import cbr_logging


class FakeImage:
    def __init__(self, fig):
        self.fig = fig


class FakeTable:
    def __init__(self, columns):
        self.columns = columns
        self.rows = []

    def add_data(self, *row):
        self.rows.append(row)


class FakeRun:
    def __init__(self):
        self.logged = []

    def log(self, data):
        self.logged.append(data)


def _sample(idx):
    volume = torch.full((1, 4, 4, 4), float(idx))
    return {
        "id": idx,
        "orig_id": f"sample_{idx}",
        "category": "synthetic",
        "patch_id": 0,
        "c1": volume,
        "c2": volume,
    }


def test_cbr_spacing_logging_writes_local_scalars_tables_and_images(tmp_path, monkeypatch):
    monkeypatch.setattr(cbr_logging.wandb, "Image", FakeImage)
    monkeypatch.setattr(cbr_logging.wandb, "Table", FakeTable)

    cfg = SimpleNamespace(
        eval=SimpleNamespace(
            cbr=SimpleNamespace(
                query_table_max_samples=1,
                retrieved_table_max_samples=1,
                top_ks=[1],
            )
        )
    )
    eval_outputs = {
        "dataset": [_sample(0), _sample(1)],
        "pred_p_paired_12": torch.tensor([[0.9, 0.1], [0.2, 0.8]]),
        "pred_p_paired_21": torch.tensor([[0.9, 0.2], [0.1, 0.8]]),
        "per_query_12": [
            {"query_index": 0, "positive_rank": 1, "pred_p_paired": 0.9},
            {"query_index": 1, "positive_rank": 1, "pred_p_paired": 0.8},
        ],
        "per_query_21": [
            {"query_index": 0, "positive_rank": 1, "pred_p_paired": 0.9},
            {"query_index": 1, "positive_rank": 1, "pred_p_paired": 0.8},
        ],
        "ranked_12": torch.tensor([[0, 1], [1, 0]]),
        "ranked_21": torch.tensor([[0, 1], [1, 0]]),
        "results": {
            "spacing": [1.0, 1.0, 1.0],
            "c1_to_c2": {"num_queries": 2, "mean_rank": 1.0, "recall@1": 1.0},
            "c2_to_c1": {"num_queries": 2, "mean_rank": 1.0, "recall@1": 1.0},
            "avg": {"num_queries": 2, "mean_rank": 1.0, "recall@1": 1.0},
        },
    }

    cbr_logging.log_single_spacing(
        cfg=cfg,
        spacing_name="1_0mm",
        eval_outputs=eval_outputs,
        wandb_run=FakeRun(),
        local_dir=tmp_path,
    )

    assert (tmp_path / "1_0mm" / "scalars.json").exists()
    assert (tmp_path / "1_0mm" / "results.json").exists()

    query_table_dir = tmp_path / "1_0mm" / "query_metrics"
    query_table = pd.read_csv(query_table_dir / "table.csv")
    assert query_table.loc[0, "visualization"] == "images/query_000000.png"
    assert (query_table_dir / "images" / "query_000000.png").exists()

    pair_table_dir = tmp_path / "1_0mm" / "retrieved_pairs_c1_to_c2"
    pair_table = pd.read_csv(pair_table_dir / "table.csv")
    assert pair_table.loc[0, "retrieved_visualization"] == (
        "images/query_000000_candidate_000000.png"
    )
    assert pair_table.loc[0, "gt_visualization"] == (
        "images/query_000000_gt_candidate_000000.png"
    )
    assert pair_table.loc[0, "gt_candidate_index"] == 0
    assert pair_table.loc[0, "gt_score"] == pytest.approx(0.9)
    assert (pair_table_dir / "images" / "query_000000_candidate_000000.png").exists()
    assert (
        pair_table_dir / "images" / "query_000000_gt_candidate_000000.png"
    ).exists()
