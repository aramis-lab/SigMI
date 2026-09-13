"""adapt FireANTs 1.5.0 symmetric registration to our mapping metrics."""

from functools import partial
from importlib.metadata import version

from hydra.utils import instantiate
from fireants.io.image import BatchedImages, Image
from fireants.interpolator import fireants_interpolator
from fireants.registration.syn import SyNRegistration
from fireants.registration.greedy import GreedyRegistration
from fireants.utils.util import compose_warp
from fireants.utils.warputils import InverseConsistencyOperator
from omegaconf import OmegaConf
import SimpleITK as sitk
import torch
from torch import nn
import torch.nn.functional as F

from eval.registration.mapping_utils import (
    identity_mapping_filter,
    mapping_values_and_mask,
    registration_sample_mapping,
    tensor_to_mapping,
)
from eval.registration.solvers.interface import RegistrationSolver


def _fireants_images(mapping, affine, dtype=torch.float32):
    """cross the xyz/zyx boundary once, retaining physical image geometry."""
    values, mask = mapping_values_and_mask(mapping)
    shape = tuple(values.shape[2:])
    itk = sitk.Image(list(shape), sitk.sitkFloat32)
    spacing = affine[:3, :3].norm(dim=0)
    direction = affine[:3, :3] / spacing
    itk.SetSpacing(spacing.tolist())
    itk.SetDirection(direction.flatten().tolist())
    itk.SetOrigin(affine[:3, 3].tolist())
    image = Image(itk, device=values.device, dtype=values.dtype)
    image.array = torch.cat([values, mask.to(values)], dim=1).permute(0, 1, 4, 3, 2).contiguous()
    image.array = image.array.to(dtype)
    image.torch2phy = image.torch2phy.to(dtype)
    image.phy2torch = image.phy2torch.to(dtype)
    image.channels = image.array.shape[1]
    return BatchedImages([image])


def _midpoint_mapping(array, affine, full_shape, mask_threshold):
    """restore xyz values on the current align-corners midpoint grid."""
    # Mapping geometry stays float32; gradients cast back to the solver dtype.
    values = array.float().permute(0, 1, 4, 3, 2)
    current_shape = values.shape[2:]
    resize = torch.eye(4, dtype=affine.dtype)
    resize[:3, :3] = torch.diag(torch.tensor([
        (original - 1) / (current - 1)
        for original, current in zip(full_shape, current_shape)
    ], dtype=affine.dtype))
    return tensor_to_mapping(
        values[:, :-1], values[:, -1:] > mask_threshold, affine @ resize,
    )


class MappingSyNLoss(nn.Module):
    """score both midpoint images directly without fixed-image caching."""

    def __init__(self, metric, fixed_affine, fixed_shape, solver_cfg):
        super().__init__()
        self.metric = metric
        self.metric.memory_efficient_backward = bool(solver_cfg.memory_efficient_backward)
        self.fixed_affine = fixed_affine
        self.fixed_shape = fixed_shape
        self.mask_threshold = float(solver_cfg.mask_threshold)
        # Hard fixed-image histogram bins need the reverse objective for its warp.
        self.symmetrize = (
            not metric.differentiable_in_fixed_image
            or (bool(solver_cfg.symmetrize_asymmetric_metrics) and not metric.is_symmetric)
        )
        self.metric_optimizers = metric.optimizers()
        self.history = []
        self.scale = 1
        self.stage_step = 0
        self.stage_callback = None

    def set_current_scale_and_iterations(self, scale, iterations):
        if self.stage_callback is not None and self.stage_step > 0:
            self.stage_callback(len(self.history))
        self.scale = scale
        self.stage_step = 0

    def score(self, moving, fixed):
        fixed = _midpoint_mapping(fixed, self.fixed_affine, self.fixed_shape, self.mask_threshold)
        moving = _midpoint_mapping(moving, self.fixed_affine, self.fixed_shape, self.mask_threshold)
        for optimizer in self.metric_optimizers:
            optimizer.zero_grad()
        loss = self.metric.loss(fixed, moving)
        if self.symmetrize:
            loss = (loss + self.metric.loss(moving, fixed, cache_key=1)) / 2
        return loss

    def forward(self, moving, fixed):
        loss = self.score(moving, fixed)
        self.stage_step += 1
        self.history.append({
            "step": len(self.history) + 1,
            "stage": f"syn_scale_{self.scale}",
            "stage_step": self.stage_step,
            "loss": float(loss.detach().cpu()),
        })
        return loss

    def step_metric(self, upstream_step, loss):
        """step learned metric state after upstream finishes the shared backward."""
        upstream_step(loss)
        for optimizer in self.metric_optimizers:
            optimizer.step()


def _build_registration(fixed, moving, loss, cfg):
    """pass Hydra settings to the unchanged upstream compositive SyN loop."""
    assert version("fireants") == "1.5.0"
    assert str(cfg.deformation_type) == "compositive"
    assert not bool(cfg.optimizer_params.freeform), "SyN requires diffeomorphic updates"
    assert not bool(cfg.inverse.optimizer_params.freeform)
    assert len(cfg.scales) == len(cfg.iterations)
    assert float(cfg.scales[-1]) == 1, "finish on the native grid before composing the inverse"
    assert float(cfg.inverse.scales[-1]) == 1
    assert all(size >= 32 for size in fixed.shape[2:]), "FireANTs requires at least 32 voxels per fixed axis"
    fireants_interpolator.use_ffo = bool(cfg.use_fused_ops)
    registration = SyNRegistration(
        scales=list(cfg.scales), iterations=list(cfg.iterations),
        fixed_images=fixed, moving_images=moving,
        loss_type="masked_custom", custom_loss=loss,
        deformation_type=str(cfg.deformation_type),
        optimizer=str(cfg.optimizer), optimizer_lr=float(cfg.optimizer_lr),
        optimizer_params=OmegaConf.to_container(cfg.optimizer_params, resolve=True),
        smooth_grad_sigma=float(cfg.smooth_grad_sigma),
        smooth_warp_sigma=float(cfg.smooth_warp_sigma),
        tolerance=float(cfg.tolerance), max_tolerance_iters=int(cfg.max_tolerance_iters),
        blur=bool(cfg.blur), reduction="mean", dtype=getattr(torch, cfg.dtype),
        progress_bar=bool(cfg.progress_bar),
        warp_reg=instantiate(cfg.warp_reg),
        displacement_reg=instantiate(cfg.displacement_reg),
        init_affine=torch.tensor(cfg.init_affine, device=fixed.device, dtype=getattr(torch, cfg.dtype))[None],
    )
    registration.rev_warp.step = partial(loss.step_metric, registration.rev_warp.step)
    return registration


def _solution_grid(registration, cfg):
    """use upstream inversion and composition with an explicit inverse schedule."""
    native_shape = registration.fixed_images.shape[2:]
    forward, reverse = [
        F.interpolate(warp.get_warp().permute(0, 4, 1, 2, 3), size=native_shape,
                      mode="trilinear", align_corners=True).permute(0, 2, 3, 4, 1)
        for warp in (registration.fwd_warp, registration.rev_warp)
    ]
    # Same inverse problem and initialization as upstream compositive_warp_inverse;
    # expose its otherwise hard-coded optimizer and convergence settings to Hydra.
    inverse_registration = GreedyRegistration(
        fixed_images=registration.fixed_images, moving_images=registration.fixed_images,
        scales=list(cfg.inverse.scales), iterations=list(cfg.inverse.iterations),
        loss_type="noop", deformation_type="compositive",
        optimizer=str(cfg.inverse.optimizer), optimizer_lr=float(cfg.inverse.optimizer_lr),
        optimizer_params=OmegaConf.to_container(cfg.inverse.optimizer_params, resolve=True),
        displacement_reg=InverseConsistencyOperator(reverse, registration.fixed_images),
        smooth_grad_sigma=float(cfg.inverse.smooth_grad_sigma),
        smooth_warp_sigma=float(cfg.inverse.smooth_warp_sigma),
        tolerance=float(cfg.inverse.tolerance),
        max_tolerance_iters=int(cfg.inverse.max_tolerance_iters),
        blur=bool(cfg.inverse.blur), dtype=reverse.dtype,
        progress_bar=bool(cfg.progress_bar),
    )
    with torch.no_grad():
        inverse_shape = inverse_registration.warp.warp.shape[1:-1]
        initial_inverse = F.interpolate(
            reverse.permute(0, 4, 1, 2, 3), size=inverse_shape,
            mode="trilinear", align_corners=True,
        ).permute(0, 2, 3, 4, 1)
        inverse_registration.warp.warp.copy_(-initial_inverse)
    with torch.enable_grad():
        inverse_registration.optimize()
    inverse = inverse_registration.warp.get_warp()
    composed = compose_warp(forward, inverse)
    affine = (
        registration.moving_images.get_phy2torch()
        @ registration.affine @ registration.fixed_images.get_torch2phy()
    )[:, :3]
    identity = F.affine_grid(affine, registration.fixed_images.shape, align_corners=True)
    return identity + composed


def _evaluator_output(grid, moving_values):
    """convert a FireANTs sampling grid to xyz voxel offsets and warped values."""
    # Report voxel offsets in float32 after the solver finishes.
    grid = grid.float()
    moving_shape = moving_values.shape[2:]
    scale = grid.new_tensor([(size - 1) / 2 for size in moving_shape])
    moving_voxels = ((grid + 1) * scale).permute(0, 4, 3, 2, 1)
    fixed_shape = moving_voxels.shape[2:]
    fixed_voxels = torch.stack(torch.meshgrid(*[
        torch.arange(size, device=grid.device, dtype=grid.dtype) for size in fixed_shape
    ], indexing="ij"))[None]
    displacement = moving_voxels - fixed_voxels
    warped = F.grid_sample(
        moving_values.permute(0, 1, 4, 3, 2).contiguous(), grid,
        align_corners=True, mode="bilinear", padding_mode="zeros",
    ).permute(0, 1, 4, 3, 2)
    return displacement[0].detach().cpu().float(), warped.detach().cpu().float()


class FireANTsSyNSolver(RegistrationSolver):
    """run symmetric midpoint optimization with any project mapping metric."""

    name = "fireants_syn"

    def __init__(self, registration_cfg, device):
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)

    def register(self, metric, sample, sample_dir):
        cfg = self.registration_cfg.solver
        assert self.device.type in ("cpu", "cuda")
        fixed_raw = registration_sample_mapping(sample, "fixed", self.device, bool(self.registration_cfg.solver.use_masks))
        moving_raw = registration_sample_mapping(sample, "moving", self.device, bool(self.registration_cfg.solver.use_masks))
        fixed = metric.preprocess(fixed_raw, "fixed", identity_mapping_filter)
        moving = metric.preprocess(moving_raw, "moving", identity_mapping_filter)
        assert fixed.coordinate_system.spatial_shape == fixed_raw.coordinate_system.spatial_shape
        assert moving.coordinate_system.spatial_shape == moving_raw.coordinate_system.spatial_shape
        metric.initialize_pair(fixed, moving)
        metric.maybe_fit_for_fixed_deformation(fixed, moving)
        fixed_images = _fireants_images(fixed, sample["fixed_nifti_affine"], getattr(torch, cfg.dtype))
        moving_images = _fireants_images(moving, sample["moving_nifti_affine"], getattr(torch, cfg.dtype))
        loss = MappingSyNLoss(metric, sample["fixed_nifti_affine"], sample["fixed"].shape[2:], cfg)
        registration = _build_registration(fixed_images, moving_images, loss, cfg)
        initial_affine = (
            moving_images.get_phy2torch() @ registration.affine @ fixed_images.get_torch2phy()
        )[:, :3]
        initial_grid = F.affine_grid(initial_affine, fixed_images.shape, align_corners=True)
        moving_values = sample["moving"].to(device=self.device, dtype=torch.float32)
        with torch.no_grad():
            initial_loss = loss.score(
                F.grid_sample(moving_images(), initial_grid, align_corners=True), fixed_images(),
            ).item()
        debug = []

        def capture_stage(step):
            with torch.no_grad():
                snapshot_grid = _solution_grid(registration, cfg)
                displacement, warped = _evaluator_output(snapshot_grid, moving_values)
            debug.append({"step": step, "warped_moving": warped, "displacement": displacement})

        if sample_dir is not None:
            loss.stage_callback = capture_stage
        registration.optimize()
        with torch.no_grad():
            grid = _solution_grid(registration, cfg)
            displacement, warped = _evaluator_output(grid, moving_values)
            final_loss = loss.score(
                F.grid_sample(moving_images(), grid, align_corners=True), fixed_images(),
            ).item()
        if sample_dir is not None and loss.stage_step > 0:
            debug.append({"step": len(loss.history), "warped_moving": warped, "displacement": displacement})
        history = [{"step": 0, "stage": "initial", "stage_step": 0, "loss": initial_loss}]
        history.extend(loss.history)
        history.append({"step": len(loss.history) + 1, "stage": "final", "stage_step": 0, "loss": final_loss})
        return {
            "affine": sample["initial_affine"].clone(),
            "displacement": displacement, "warped_moving": warped,
            "history": history, "debug_warped": debug,
        }
