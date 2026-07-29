import torch
from tqdm import tqdm

from eval.registration.solvers.interface import RegistrationSolver
from data.registration_transforms import (
    affine_to_voxel_displacement,
    warp_image,
)


class TorchAffineSolver(RegistrationSolver):
    name = "torch_affine"

    def __init__(self, registration_cfg, device):
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)

    def register(self, metric, sample, sample_dir):
        solver_cfg = self.registration_cfg.solver
        device = self.device
        fixed = sample["fixed"].to(device)
        moving = sample["moving"].to(device)
        metric.init_fixed(fixed)

        delta = torch.zeros((3, 4), device=device, dtype=fixed.dtype, requires_grad=True)
        identity = torch.eye(4, device=device, dtype=fixed.dtype)
        optimizer_params = [
            {"params": [delta], "lr": float(solver_cfg.learning_rate)},
        ]
        metric_params = list(metric.parameters()) if hasattr(metric, "parameters") else []
        if len(metric_params) > 0:
            optimizer_params.append(
                {
                    "params": metric_params,
                    "lr": float(self.registration_cfg.metric.learning_rate),
                }
            )
        optimizer = torch.optim.Adam(optimizer_params)
        history = []
        patch_counts = []
        debug_warped = []
        debug_steps = {
            int(v) for v in self.registration_cfg.visualization.step_indices
        }
        progress = tqdm(
            range(int(solver_cfg.n_steps)),
            desc=f"{sample['sample_id']} | register",
            leave=False,
        )
        for step in progress:
            optimizer.zero_grad()
            affine = identity.clone()
            affine[:3] = affine[:3] + delta
            warped = warp_image(moving, affine)
            loss, patch_count = metric.loss_and_backward(fixed, warped)
            patch_counts.append(patch_count)
            reg_loss = solver_cfg.affine_regularization * delta.square().mean()
            total_loss = loss + reg_loss
            reg_loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(
                    -float(solver_cfg.delta_clamp_abs),
                    float(solver_cfg.delta_clamp_abs),
                )

            row = {
                "step": int(step),
                "loss": float(loss.detach().cpu()),
                "total_loss": float(total_loss.detach().cpu()),
            }
            history.append(row)
            if int(step) in debug_steps:
                debug_warped.append(
                    {
                        "step": int(step),
                        "warped_moving": warped.detach().cpu(),
                    }
                )
            progress.set_postfix(loss=f"{row['loss']:.4f}")

        mean_patch_count = sum(patch_counts) / len(patch_counts)
        affine = identity.clone()
        affine[:3] = affine[:3] + delta.detach()
        warped = warp_image(moving, affine)
        with torch.no_grad():
            final_loss, _ = metric.loss(fixed, warped)
            final_reg_loss = (
                solver_cfg.affine_regularization * delta.detach().square().mean()
            )
            final_total_loss = final_loss + final_reg_loss
        history.append(
            {
                "step": int(solver_cfg.n_steps),
                "loss": float(final_loss.detach().cpu()),
                "total_loss": float(final_total_loss.detach().cpu()),
            }
        )
        solution = {
            "affine": affine.detach().cpu(),
            "displacement": affine_to_voxel_displacement(
                affine,
                sample["moving"].shape[2:],
            ).detach().cpu(),
            "warped_moving": warped.detach().cpu(),
            "history": history,
            "debug_warped": debug_warped,
            "mean_original_resolution_patch_count": mean_patch_count,
        }
        return solution
