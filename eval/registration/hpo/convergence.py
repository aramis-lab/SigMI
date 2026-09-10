import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from optuna.trial import TrialState


def write_convergence(study, output_dir, metric):
    """save observed scores and the best-so-far curve after each trial."""
    trials = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    if not trials:
        return
    maximize = study.direction.name == "MAXIMIZE"
    best = float(trials[0].value)
    rows = []
    for trial in trials:
        value = float(trial.value)
        best = max(best, value) if maximize else min(best, value)
        rows.append({
            "trial": trial.number + 1,
            "objective": value,
            "best_so_far": best,
        })
    output_dir = Path(output_dir)
    with (output_dir / "convergence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.scatter([r["trial"] for r in rows], [r["objective"] for r in rows],
                 label="Observed validation score", color="#9aabbc", s=28)
    axis.step([r["trial"] for r in rows], [r["best_so_far"] for r in rows],
              where="post", label="Best so far", color="#245b83", linewidth=2)
    axis.set(xlabel="Trial (1-based)", ylabel=metric,
             title=f"{study.study_name}: {'maximize' if maximize else 'minimize'}")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.savefig(output_dir / "convergence.png", dpi=180)
    figure.savefig(output_dir / "convergence.pdf")
