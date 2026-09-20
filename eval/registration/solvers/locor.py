# source: honkamj/locor src/locor/{registration,default_config,config_parameters}.py
# revision: d1b67058ba5e54d09283bb31b9d12d058881188f; unmodified core in ../locor_upstream/.
# ReMIND2Reg 2025 fork: honkamj/locor_remind2reg25; unique core in ../locor_upstream/remind2reg/.
"""adapt upstream LoCoR's complete registration to the evaluator contract."""

from composable_mapping import LinearInterpolator
import torch

from eval.registration.locor_upstream.affine_transformation import (
    AffineTransformationTypeDefinition,
)
from eval.registration.locor_upstream.config_parameters import (
    ImageParameters,
    RegularizationParameters,
)
from eval.registration.locor_upstream import config_parameters as default_parameters
from eval.registration.locor_upstream.remind2reg import config_parameters as remind_parameters
from eval.registration.locor_upstream.remind2reg.diffusion import Diffusion
from eval.registration.locor_upstream.remind2reg.registration import register as register_remind
from eval.registration.locor_upstream.registration import register
from eval.registration.locor_upstream.regularization import BendingEnergy
from eval.registration.mapping_utils import (
    moving_voxel_displacement,
    registration_sample_mapping,
)
from eval.registration.solvers.interface import RegistrationSolver


def _image_parameters(cfg, voxel_spacing):
    """convert stage spacing multipliers to upstream physical spacing."""
    if cfg is None:
        return None
    spacing = float(cfg.image_sampling_spacing_multiplier) * voxel_spacing
    return ImageParameters(
        image_sampling_spacing=spacing,
        similarity_sliding_window_stride=list(cfg.similarity_sliding_window_stride),
        similarity_sliding_window_std=float(cfg.similarity_sliding_window_std) * spacing,
        sampling_coordinates_padding=cfg.sampling_coordinates_padding,
        matrix_solve_epsilon=float(cfg.matrix_solve_epsilon),
        similarity_logarithm_epsilon=float(cfg.similarity_logarithm_epsilon),
        truncate_sliding_window_at_n_stds=float(cfg.truncate_sliding_window_at_n_stds),
        truncate_image_smoothing_at_n_stds=float(cfg.truncate_image_smoothing_at_n_stds),
    )


def _regularization_parameters(cfg, image_parameters):
    """apply the explicit stage weight and optional upstream spacing scaling."""
    if cfg is None:
        return None
    losses = {"bending_energy": BendingEnergy, "diffusion": Diffusion}
    weight = float(cfg.weight)
    if cfg.scale_weight_by_image_sampling_spacing_squared:
        weight *= float(image_parameters.image_sampling_spacing.amin()) ** 2
    return RegularizationParameters(weight=weight, loss=losses[cfg.loss]())


def build_locor_parameters(solver_cfg, reference, moving):
    """translate Hydra's complete stage configuration into upstream dataclasses."""
    types = remind_parameters if solver_cfg.name == "locor_remind2reg" else default_parameters
    reference_spacing = reference.coordinate_system.grid_spacing_cpu()
    moving_spacing = moving.coordinate_system.grid_spacing_cpu()
    initial = solver_cfg.initial
    affine_stage = None
    if initial.enabled:
        affine_stage = types.AffineStageParameters(
            n_iterations=int(initial.n_iterations),
            feature_learning_rate=float(initial.feature_learning_rate),
            transformation_learning_rate=float(initial.transformation_learning_rate),
            reference_image_parameters=_image_parameters(
                initial.reference_image_parameters, reference_spacing,
            ),
            moving_image_parameters=_image_parameters(
                initial.moving_image_parameters, moving_spacing,
            ),
            transformation_type=AffineTransformationTypeDefinition(
                translation=bool(initial.transformation_type.translation),
                rotation=bool(initial.transformation_type.rotation),
                scale=bool(initial.transformation_type.scale),
                shear=bool(initial.transformation_type.shear),
            ),
        )
    dense_stages = []
    for stage in solver_cfg.dense_stages:
        reference_image = _image_parameters(stage.reference_image_parameters, reference_spacing)
        moving_image = _image_parameters(stage.moving_image_parameters, moving_spacing)
        dense_stages.append(types.DenseStageParameters(
            n_iterations=int(stage.n_iterations),
            feature_learning_rate=float(stage.feature_learning_rate),
            deformation_learning_rate=float(stage.deformation_learning_rate),
            deformation_sampling_spacing=(
                float(stage.deformation_sampling_spacing_multiplier) * reference_spacing
            ),
            spline_grid_spacing=float(stage.spline_grid_spacing_multiplier) * reference_spacing,
            reference_image_parameters=reference_image,
            moving_image_parameters=moving_image,
            reference_regularization_parameters=_regularization_parameters(
                stage.reference_regularization_parameters, reference_image,
            ),
            moving_regularization_parameters=_regularization_parameters(
                stage.moving_regularization_parameters, moving_image,
            ),
            n_scalings_and_squarings=int(stage.n_scalings_and_squarings),
        ))
    features = []
    for cfg in (solver_cfg.feature_extraction_parameters_reference,
                solver_cfg.feature_extraction_parameters_moving):
        if cfg is None:
            features.append(None)
        else:
            extra = {}
            if types is remind_parameters:
                extra = dict(
                    use_derivative_magnitude=bool(cfg.use_derivative_magnitude),
                    n_groups=int(cfg.n_groups),
                )
            features.append(types.FeatureExtractionParameters(
                n_features=int(cfg.n_features), n_hidden_features=list(cfg.n_hidden_features),
                **extra,
            ))
    extra = {}
    if types is remind_parameters:
        extra = dict(
            min_max_normalize=bool(solver_cfg.min_max_normalize),
            reference_preprocessing_parameters=tuple(
                types.PreprocessingParameters(**cfg)
                for cfg in solver_cfg.reference_preprocessing_parameters
            ),
            moving_preprocessing_parameters=tuple(
                types.PreprocessingParameters(**cfg)
                for cfg in solver_cfg.moving_preprocessing_parameters
            ),
        )
    return types.RegistrationParameters(
        feature_extraction_parameters_reference=features[0],
        feature_extraction_parameters_moving=features[1],
        affine_stage_parameters=affine_stage,
        dense_stage_parameters=dense_stages,
        **extra,
    )


class LoCoRSolver(RegistrationSolver):
    """run upstream's joint feature learning and bidirectional registration."""

    name = "locor"
    standalone = True

    def __init__(self, registration_cfg, device):
        assert registration_cfg.metric is None, "standalone LoCoR requires metric=null"
        self.registration_cfg = registration_cfg
        self.device = torch.device(device)

    def register(self, metric, sample, sample_dir):
        assert metric is None, "standalone LoCoR does not accept an external metric"
        solver_cfg = self.registration_cfg.solver
        if solver_cfg.use_masks:
            assert sample["fixed_mask"] is not None
            if solver_cfg.name == "locor":
                assert sample["moving_mask"] is not None
        reference = registration_sample_mapping(sample, "fixed", "cpu", solver_cfg.use_masks)
        moving = registration_sample_mapping(sample, "moving", "cpu", solver_cfg.use_masks)
        parameters = build_locor_parameters(solver_cfg, reference, moving)
        register_method = register_remind if solver_cfg.name == "locor_remind2reg" else register
        deformation, _ = register_method(
            reference=reference,
            moving=moving,
            parameters=parameters,
            devices=[self.device],
        )
        moving = moving.cast(device=deformation.device).modify_sampler(
            LinearInterpolator(extrapolation_mode="zeros")
        )
        deformation = deformation.resample_to(
            reference.coordinate_system.cast(device=deformation.device)
        )
        displacement = moving_voxel_displacement(deformation, moving)[0]
        displacement = displacement.detach().cpu().contiguous().float()
        warped = (moving @ deformation).resample_to(deformation.coordinate_system)
        warped_values = warped.sample().generate_values().detach().cpu().float()
        final_step = sum(stage.n_iterations for stage in parameters.dense_stage_parameters)
        if parameters.affine_stage_parameters is not None:
            final_step += parameters.affine_stage_parameters.n_iterations
        # Upstream returns final mappings, without loss history or stage callbacks.
        history = [{"step": final_step, "stage": self.name, "stage_step": final_step, "loss": None}]
        debug_warped = []
        if sample_dir is not None:
            debug_warped.append({
                "step": final_step,
                "warped_moving": warped_values,
                "displacement": displacement,
            })
        return {
            "affine": sample["initial_affine"].clone(),
            "displacement": displacement,
            "warped_moving": warped_values,
            "history": history,
            "debug_warped": debug_warped,
        }
