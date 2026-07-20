from eval.registration.solvers.interface import RegistrationSolver
from eval.registration.transforms import warp_image


class IdentitySolver(RegistrationSolver):
    name = "identity"

    def register(self, metric, sample, sample_dir):
        affine = sample["initial_affine"].clone()
        warped = warp_image(sample["moving"], affine)
        metric.init_fixed(sample["fixed"])
        loss, patch_count = metric.loss(sample["fixed"], warped)
        solution = {
            "affine": affine.detach().cpu(),
            "warped_moving": warped.detach().cpu(),
            "history": [{"step": 0, "loss": float(loss.detach().cpu())}],
            "debug_warped": [
                {"step": 0, "warped_moving": warped.detach().cpu()},
            ],
            "mean_original_resolution_patch_count": patch_count,
        }
        return solution
