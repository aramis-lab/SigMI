import json
from pathlib import Path
import subprocess

import torch


class ComparisonReport:
    """collect compact numeric comparisons and fail after writing the report."""

    def __init__(self, name):
        self.name = name
        self.rows = []

    def close(self, name, modular, upstream, atol=1.0e-6, rtol=1.0e-6):
        modular = modular.detach().cpu()
        upstream = upstream.detach().cpu()
        assert modular.shape == upstream.shape, (
            f"{name}: shape mismatch {tuple(modular.shape)} != "
            f"{tuple(upstream.shape)}"
        )
        difference = (modular - upstream).abs()
        row = {
            "name": name,
            "shape": list(modular.shape),
            "max_abs": float(difference.max()) if difference.numel() else 0.0,
            "mean_abs": float(difference.mean()) if difference.numel() else 0.0,
            "atol": float(atol),
            "rtol": float(rtol),
            "passed": bool(torch.allclose(modular, upstream, atol=atol, rtol=rtol)),
        }
        self.rows.append(row)

    def exact(self, name, modular, upstream):
        modular = modular.detach().cpu()
        upstream = upstream.detach().cpu()
        assert modular.shape == upstream.shape, (
            f"{name}: shape mismatch {tuple(modular.shape)} != "
            f"{tuple(upstream.shape)}"
        )
        self.rows.append(
            {
                "name": name,
                "shape": list(modular.shape),
                "passed": bool(torch.equal(modular, upstream)),
            }
        )

    def write(self, output_path, metadata):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "check": self.name,
            "passed": all(row["passed"] for row in self.rows),
            "metadata": metadata,
            "comparisons": self.rows,
        }
        output_path.write_text(json.dumps(result, indent=2) + "\n")
        status = "PASS" if result["passed"] else "FAIL"
        print(f"{status} {self.name}: {len(self.rows)} tensor comparisons")
        print(f"wrote {output_path}")
        for row in self.rows:
            if not row["passed"]:
                print(f"FAIL {row['name']}: max_abs={row.get('max_abs', 'n/a')}")
        assert result["passed"], f"parity check failed; inspect {output_path}"


def checked_out_commit(repository, expected):
    """return the checkout revision and require the documented upstream commit."""
    actual = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert actual == expected, f"expected {expected}, found {actual} in {repository}"
    return actual


def optimizer_recorder(base_adam, records):
    """build an Adam subclass that snapshots parameters and moment state per step."""

    class RecordingAdam(base_adam):
        def __init__(self, params, *args, **kwargs):
            super().__init__(params, *args, **kwargs)
            self.record_index = len(records)
            records.append(
                {
                    "defaults": {
                        "lr": float(self.defaults["lr"]),
                        "betas": [float(value) for value in self.defaults["betas"]],
                        "eps": float(self.defaults["eps"]),
                        "weight_decay": float(self.defaults["weight_decay"]),
                    },
                    "snapshots": [self._snapshot()],
                }
            )

        def _snapshot(self):
            parameters = [
                parameter.detach().cpu().reshape(-1).clone()
                for group in self.param_groups
                for parameter in group["params"]
            ]
            moment_one = []
            moment_two = []
            steps = []
            for group in self.param_groups:
                for parameter in group["params"]:
                    state = self.state[parameter]
                    moment_one.append(
                        state.get("exp_avg", torch.zeros_like(parameter))
                        .detach()
                        .cpu()
                        .reshape(-1)
                        .clone()
                    )
                    moment_two.append(
                        state.get("exp_avg_sq", torch.zeros_like(parameter))
                        .detach()
                        .cpu()
                        .reshape(-1)
                        .clone()
                    )
                    steps.append(int(state.get("step", 0)))
            return {
                "parameters": torch.cat(parameters),
                "exp_avg": torch.cat(moment_one),
                "exp_avg_sq": torch.cat(moment_two),
                "steps": torch.tensor(steps, dtype=torch.int64),
            }

        def step(self, closure=None):
            loss = super().step(closure=closure)
            records[self.record_index]["snapshots"].append(self._snapshot())
            return loss

    return RecordingAdam


def compare_optimizer_records(
    report,
    modular,
    upstream,
    prefix,
    atol=1.0e-6,
    rtol=1.0e-6,
):
    """compare Adam hyperparameters, weights, moments, and counters in order."""
    assert len(modular) == len(upstream), (
        f"{prefix}: optimizer count mismatch {len(modular)} != {len(upstream)}"
    )
    for optimizer_index, (modular_optimizer, upstream_optimizer) in enumerate(
        zip(modular, upstream)
    ):
        assert modular_optimizer["defaults"] == upstream_optimizer["defaults"], (
            f"{prefix}: optimizer {optimizer_index} hyperparameters differ"
        )
        modular_snapshots = modular_optimizer["snapshots"]
        upstream_snapshots = upstream_optimizer["snapshots"]
        assert len(modular_snapshots) == len(upstream_snapshots), (
            f"{prefix}: optimizer {optimizer_index} step count differs"
        )
        for step, (modular_snapshot, upstream_snapshot) in enumerate(
            zip(modular_snapshots, upstream_snapshots)
        ):
            name = f"{prefix}/optimizer_{optimizer_index}/step_{step}"
            report.close(
                f"{name}/parameters",
                modular_snapshot["parameters"],
                upstream_snapshot["parameters"],
                atol=atol,
                rtol=rtol,
            )
            report.close(
                f"{name}/exp_avg",
                modular_snapshot["exp_avg"],
                upstream_snapshot["exp_avg"],
                atol=atol,
                rtol=rtol,
            )
            report.close(
                f"{name}/exp_avg_sq",
                modular_snapshot["exp_avg_sq"],
                upstream_snapshot["exp_avg_sq"],
                atol=atol,
                rtol=rtol,
            )
            report.exact(
                f"{name}/steps",
                modular_snapshot["steps"],
                upstream_snapshot["steps"],
            )
