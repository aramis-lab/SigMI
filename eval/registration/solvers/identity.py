from data.registration_transforms import (
    affine_to_voxel_displacement,
    warp_image,
)
from eval.registration.metrics.interface import (
    mapping_from_values,
    mapping_values_and_mask,
)
from eval.registration.solvers.interface import (
    RegistrationSolver,
    preprocess_metric_inputs,
)


class IdentitySolver(RegistrationSolver):
    name = "identity"

    def register(self, metric, sample, sample_dir):
        affine = sample["initial_affine"].clone()
        displacement = affine_to_voxel_displacement(
            affine,
            sample["moving"].shape[2:],
        ).detach().cpu()
        warped = warp_image(sample["moving"], affine)
        fixed_metric, moving_metric = preprocess_metric_inputs(
            metric=metric,
            sample=sample,
            device=sample["fixed"].device,
        )
        moving_values, moving_mask = mapping_values_and_mask(moving_metric)
        warped_metric = mapping_from_values(
            warp_image(moving_values, affine),
            fixed_metric,
            warp_image(moving_mask.float(), affine) > 0.999,
        )
        metric.init_fixed(fixed_metric)
        loss, patch_count = metric.loss(fixed_metric, warped_metric)
        solution = {
            "affine": affine.detach().cpu(),
            "displacement": displacement,
            "warped_moving": warped.detach().cpu(),
            "history": [
                {
                    "step": 0,
                    "stage": "identity",
                    "stage_step": 0,
                    "loss": float(loss.detach().cpu()),
                }
            ],
            "debug_warped": [
                {
                    "step": 0,
                    "warped_moving": warped.detach().cpu(),
                    "displacement": displacement,
                },
            ],
            "mean_original_resolution_patch_count": patch_count,
        }
        return solution
