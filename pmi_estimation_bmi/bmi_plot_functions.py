"""verbatim BMI plotting functions, extracted only to avoid notebook/Snakemake execution.

Original full files live in upstream/. Tests compare these function ASTs exactly.
The import wrapper and estimator color/marker registration are our additions.
Copyright (c) 2022 Paweł Czyż; see upstream/LICENSE.
"""

import json
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pandas as pd

# Our registration of the four agreed methods; NWJ/InfoNCE colors match BMI.
ESTIMATOR_COLORS = {"SigMI": "#377eb8", "RepInfoNCE": "#4daf4a", "InfoNCE": "#ff7f00", "NWJ": "#999999"}
ESTIMATOR_MARKERS = {"SigMI": "o", "RepInfoNCE": "s", "InfoNCE": "v", "NWJ": "X"}

def plot_grid(ax, grid, xrange=None, yrange=None, steps=None, **kwargs):
    yrange = yrange or xrange
    extent = (*xrange, *yrange) if yrange else None

    ax.imshow(
        grid.T,  # transpose makes the first array dim correspond to the X axis
        origin="lower",
        extent=extent,
        **kwargs,
    )


def remove_nce_dofs(fs):
    assert len(fs.shape) == 2
    return fs - fs.mean(axis=1, keepdims=True)


def plot_estimates(ax: plt.Axes, estimates_path, ground_truth_path, alpha: float = 0.1) -> None:
    df = pd.read_csv(estimates_path)
    with open(ground_truth_path) as fh:
        ground_truth = json.load(fh)

    # ax.fill_between(
    #     x_axis,
    #     [ground_truth["mi_mean"] - ground_truth["mi_std"]] * 2,
    #     [ground_truth["mi_mean"] + ground_truth["mi_std"]] * 2,
    #     alpha=0.3,
    #     color="k",
    # )

    grouped = df.groupby(['n_points', 'estimator']).estimate.agg(['mean', 'std']).reset_index()
    for estimator in grouped["estimator"].unique():
        sub_df = grouped[grouped["estimator"] == estimator]
        sub_df = sub_df.sort_values("n_points")
    
        points = sub_df["n_points"].values
        mean = sub_df["mean"].values
        std = sub_df["std"].values
    
        color = ESTIMATOR_COLORS[estimator]
    
        ax.plot(points, mean, color=color)
        ax.scatter(points, mean, color=color, marker=ESTIMATOR_MARKERS[estimator], label=estimator)
        ax.fill_between(points, mean - std, mean + std, alpha=alpha, color=color)


    # Add ground-truth information
    x_axis =[df["n_points"].min(), df["n_points"].max()] 
    ax.plot(x_axis, [ground_truth["mi_mean"]] * 2, c="k", linestyle=":")
