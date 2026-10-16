from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
import pytest

from eval.registration_score.visualization import annotation_slice_indices, fit_scales, slice_planes, render_sample


def test_global_scales_are_shared_between_datasets_and_states_but_separate_by_model(tmp_path):
    cases = []
    values_by_model = {"sigmi": [], "infonce": []}
    for dataset, offset in (("lumir", 0), ("trusted", 20)):
        for scorer, shift in (("sigmi", 0), ("infonce", 100)):
            scores = {}
            for state, change in (("initial", 0), ("final", 5)):
                values = np.arange(105, dtype=np.float32).reshape(3, 5, 7) + offset + shift + change
                path = tmp_path / f"{dataset}_{scorer}_{state}.npz"
                np.savez(path, score=values, labels=np.ones_like(values, dtype=np.int16))
                scores[f"{state}_map_path"] = str(path)
                values_by_model[scorer].extend(plane.ravel() for plane in slice_planes(values, [1, 2, 3]))
            cases.append({"identity": {"rf": 9, "dataset": dataset, "provenance": {scorer: {"checkpoint": scorer}}}, "scorer": scorer, "scores": {**scores, "landmarks": []}})
    cfg = OmegaConf.create({"scale_quantiles": [0.01, 0.99]})
    scales = fit_scales(cases, cfg)
    assert set(scales) == {"rf9_sigmi", "rf9_infonce"}
    for scorer, values in values_by_model.items():
        lower, upper = np.quantile(np.concatenate(values), [0.01, 0.99])
        assert scales[f"rf9_{scorer}"]["vmin"] == pytest.approx(lower)
        assert scales[f"rf9_{scorer}"]["vmax"] == pytest.approx(upper)
    assert scales["rf9_infonce"]["vmin"] - scales["rf9_sigmi"]["vmin"] == pytest.approx(100)


def test_render_has_two_states_three_axes_and_no_legend_on_the_images(tmp_path, monkeypatch):
    shape = (17, 21, 25)
    image = np.linspace(0, 1, np.prod(shape), dtype=np.float32).reshape(shape)
    cfg = OmegaConf.create({"figure_size": [6, 10], "dpi": 60, "colormap": "RdYlGn", "heatmap_alpha": 0.58})
    saved = []
    original_save = plt.Figure.savefig
    def inspect_figure(fig, path, **kwargs):
        saved.append((len(fig.axes), [ax.get_title() for ax in fig.axes], len(fig.legends)))
        original_save(fig, path, **kwargs)
    monkeypatch.setattr(plt.Figure, "savefig", inspect_figure)
    path = tmp_path / "case.png"
    render_sample(image, image, image[::-1], image * 8 - 4, image * 8 - 2, np.eye(4), [8, 10, 12], {"vmin": -4, "vmax": 6}, "dataset · case", path, cfg)
    assert saved[0][0] == 18 and saved[0][2] == 0
    assert set(saved[0][1]) == {"", "Fixed", "Moving", "Score"}
    assert plt.imread(path).shape[:2] == (600, 360)


def test_annotation_bounds_select_an_off_center_kidney_consistently():
    labels = np.zeros((31, 35, 39), dtype=np.int16)
    labels[3:10, 20:29, 5:16] = 1
    indices = annotation_slice_indices(labels, np.empty((0, 3)))
    assert indices == [6, 24, 10]
    assert all(plane.any() for plane in slice_planes(labels, indices))
    assert not slice_planes(labels, [15, 17, 19])[0].any()


def test_landmark_bounds_do_not_depend_on_the_model_receptive_field():
    labels = np.ones((31, 35, 39), dtype=np.int16)
    centers = np.array([[3.2, 20.4, 5.5], [9.8, 28.6, 15.9]])
    assert annotation_slice_indices(labels, centers) == [6, 24, 10]
