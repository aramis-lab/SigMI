from itertools import product
import logging
from math import prod
from random import Random, sample

from monai.data.utils import dense_patch_slices, iter_patch_slices
import torch
import torch.nn.functional as F

from eval.registration.metrics.interface import RegistrationMetric
from eval.registration.metrics.cost_volume import (
    enumerate_cost_volume,
    integer_displacement_candidates,
)
from eval.registration.metrics.deepmi_visualization import (
    save_deepmi_patch_pairs,
    save_deepmi_stage_images,
)
from eval.registration.mapping_utils import (
    mapping_from_values,
    mapping_values,
    mapping_values_and_mask,
    resample_mapping,
    sample_image_pair_and_masks,
    select_mapping_channels,
)
from eval.registration.metrics.utils import (
    metric_channel_mode,
    minmax_normalize_values,
)
from utils.offline_logging import write_json

EMBEDDING_ARCHITECTURES = ["shared_embedding", "mlp_head", "clip", "siglip"]
SYMMETRIC_ARCHITECTURES = ["shared_embedding", "clip", "siglip"]

logger = logging.getLogger(__name__)


def _control_grid_patch_slices(spatial_shape, patch_size, sampling_spacing):
    """center one patch on every regular deformation control point."""
    control_shape = tuple(size // sampling_spacing for size in spatial_shape)
    centers = product(*(range(size) for size in control_shape))
    patch_slices = []
    for control_index in centers:
        patch_center = tuple(
            index * sampling_spacing + sampling_spacing // 2
            for index in control_index
        )
        patch_slices.append(
            tuple(
                slice(
                    center - patch_size_value // 2,
                    center - patch_size_value // 2 + patch_size_value,
                )
                for center, patch_size_value in zip(patch_center, patch_size)
            )
        )
    return control_shape, patch_slices


def _displaced_patch_slices(patch_slices, displacement):
    """move patch sampling centers opposite a zero-padded tensor translation."""
    return [
        tuple(
            slice(axis_slice.start - offset, axis_slice.stop - offset)
            for axis_slice, offset in zip(patch, displacement)
        )
        for patch in patch_slices
    ]


def _regular_patch_grid_view(
    image,
    patch_size,
    sampling_spacing,
    lattice_bounds,
):
    """expose one padded regular patch lattice without copying every patch."""
    assert image.ndim == 5 and image.shape[0] == 1
    assert len(patch_size) == len(lattice_bounds) == 3
    padding = []
    crop_slices = []
    lattice_shape = []
    for spatial_size, patch_size_value, (first_index, last_index) in zip(
        image.shape[2:],
        patch_size,
        lattice_bounds,
    ):
        assert first_index <= last_index
        first_start = (
            sampling_spacing // 2
            - patch_size_value // 2
            + first_index * sampling_spacing
        )
        last_start = (
            sampling_spacing // 2
            - patch_size_value // 2
            + last_index * sampling_spacing
        )
        pad_before = max(0, -first_start)
        pad_after = max(0, last_start + patch_size_value - spatial_size)
        padding.append((pad_before, pad_after))
        crop_slices.append(
            slice(
                first_start + pad_before,
                last_start + patch_size_value + pad_before,
            )
        )
        lattice_shape.append(last_index - first_index + 1)
    flat_padding = tuple(value for pair in reversed(padding) for value in pair)
    padded = F.pad(image, flat_padding, value=0)
    patch_view = padded[(slice(None), slice(None), *crop_slices)]
    for axis, patch_size_value in enumerate(patch_size, start=2):
        patch_view = patch_view.unfold(
            axis,
            patch_size_value,
            sampling_spacing,
        )
    assert tuple(patch_view.shape[2:5]) == tuple(lattice_shape)
    assert tuple(patch_view.shape[5:]) == tuple(patch_size)
    return patch_view, tuple(lattice_shape)


class DeepMIMetric(RegistrationMetric):
    name = "deepmi"

    def __init__(self, metric_cfg, model):
        assert model is not None, "deepmi registration metric requires a checkpoint model"
        self.metric_cfg = metric_cfg
        self.model = model
        self.channel_mode = metric_channel_mode(metric_cfg)
        self.embedding_score = metric_cfg.embedding_score
        self.zero_outside_mask = metric_cfg.zero_outside_mask
        assert self.embedding_score in [
            "cosine",
            "p_joint",
        ], "DeepMI embedding_score must be cosine or p_joint"
        self.model.eval()
        self.is_symmetric = self.model.architecture in SYMMETRIC_ARCHITECTURES
        self.fixed_cache = {}
        self.local_cost_grid_cache = {}
        self.local_cost_embedding_cache = {}
        self.local_cost_moving_embeddings_by_center = {}
        self.local_cost_images = ()

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """normalize values, then apply the solver's mapping filter."""
        _ = role
        values, mask = mapping_values_and_mask(image)
        prepared = mapping_from_values(minmax_normalize_values(values), image, mask)
        prepared = mapping_filter(prepared)
        if output_coordinate_system is not None:
            prepared = resample_mapping(prepared, output_coordinate_system)
        return prepared

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        _ = fixed, moving

    def optimizers(self):
        return []

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        if self.model.architecture in EMBEDDING_ARCHITECTURES:
            return self._embedding_cost_volume(
                direction_index=direction_index,
                fixed=fixed,
                moving=moving,
                displacement_mesh=displacement_mesh,
                sampling_spacing=sampling_spacing,
            )
        return enumerate_cost_volume(
            local_costs=self.local_costs,
            direction_index=direction_index,
            fixed=fixed,
            moving=moving,
            displacement_mesh=displacement_mesh,
            sampling_spacing=sampling_spacing,
        )

    def _embedding_cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        """encode regular lattices once, then slice all displacement costs."""
        fixed_values = mapping_values(fixed)
        moving_values = mapping_values(moving)
        assert fixed_values.shape == moving_values.shape
        assert fixed_values.ndim == 5 and fixed_values.shape[0] == 1
        assert sampling_spacing > 0
        spatial_shape = tuple(int(value) for value in fixed_values.shape[2:])
        assert all(size % sampling_spacing == 0 for size in spatial_shape)
        control_shape = tuple(size // sampling_spacing for size in spatial_shape)
        patch_size = tuple(int(value) for value in self.metric_cfg.patch_size)
        assert len(patch_size) == 3
        integer_candidates = integer_displacement_candidates(displacement_mesh)
        candidate_minimum = tuple(
            int(value) for value in integer_candidates.min(dim=0).values
        )
        candidate_maximum = tuple(
            int(value) for value in integer_candidates.max(dim=0).values
        )
        fixed_model, moving_model = self.local_cost_images[direction_index]
        assert fixed_model.shape == fixed_values.shape
        assert moving_model.shape == moving_values.shape
        fixed_embeddings = self._regular_patch_embedding_lattice(
            image=fixed_model,
            patch_size=patch_size,
            sampling_spacing=sampling_spacing,
            lattice_bounds=tuple((0, size - 1) for size in control_shape),
        )
        moving_embeddings = self._regular_patch_embedding_lattice(
            image=moving_model,
            patch_size=patch_size,
            sampling_spacing=sampling_spacing,
            lattice_bounds=tuple(
                (minimum, size - 1 + maximum)
                for minimum, maximum, size in zip(
                    candidate_minimum,
                    candidate_maximum,
                    control_shape,
                )
            ),
        )
        if self.embedding_score == "cosine":
            fixed_embeddings = F.normalize(fixed_embeddings, dim=-1)
            moving_embeddings = F.normalize(moving_embeddings, dim=-1)
        costs = []
        with torch.no_grad():
            for candidate in integer_candidates.tolist():
                moving_candidate = moving_embeddings[
                    tuple(
                        slice(
                            offset - minimum,
                            offset - minimum + size,
                        )
                        for offset, minimum, size in zip(
                            candidate,
                            candidate_minimum,
                            control_shape,
                        )
                    )
                ]
                if self.embedding_score == "cosine":
                    candidate_costs = -(
                        fixed_embeddings * moving_candidate
                    ).sum(dim=-1)
                else:
                    candidate_costs = self._embedding_costs(
                        fixed_emb=fixed_embeddings.reshape(
                            -1,
                            fixed_embeddings.shape[-1],
                        ),
                        moving_emb=moving_candidate.reshape(
                            -1,
                            moving_candidate.shape[-1],
                        ),
                    ).reshape(control_shape)
                costs.append(candidate_costs)
        return torch.stack(costs)

    def _regular_patch_embedding_lattice(
        self,
        image,
        patch_size,
        sampling_spacing,
        lattice_bounds,
    ):
        """encode one regular patch lattice in bounded contiguous batches."""
        patch_view, lattice_shape = _regular_patch_grid_view(
            image=image,
            patch_size=patch_size,
            sampling_spacing=sampling_spacing,
            lattice_bounds=lattice_bounds,
        )
        batch_size = int(self.metric_cfg.patch_batch_size)
        assert batch_size > 0
        n_patches = prod(lattice_shape)
        embeddings = []
        with torch.no_grad():
            for start in range(0, n_patches, batch_size):
                flat_indices = torch.arange(
                    start,
                    min(start + batch_size, n_patches),
                    device=image.device,
                )
                first_indices = flat_indices // (lattice_shape[1] * lattice_shape[2])
                remainder = flat_indices % (lattice_shape[1] * lattice_shape[2])
                second_indices = remainder // lattice_shape[2]
                third_indices = remainder % lattice_shape[2]
                patch_batch = patch_view[
                    0,
                    :,
                    first_indices,
                    second_indices,
                    third_indices,
                ].permute(1, 0, 2, 3, 4).contiguous()
                embeddings.append(self._embedding(patch_batch).detach())
        embedding_values = torch.cat(embeddings, dim=0)
        return embedding_values.reshape(*lattice_shape, embedding_values.shape[-1])

    def initialize_pair(self, fixed, moving):
        self.local_cost_grid_cache = {}
        self.local_cost_embedding_cache = {}
        self.local_cost_moving_embeddings_by_center = {}
        fixed_values, fixed_mask = mapping_values_and_mask(fixed)
        moving_values, moving_mask = mapping_values_and_mask(moving)
        fixed = self._maybe_mask_values(fixed_values.float(), fixed_mask)
        moving = self._maybe_mask_values(moving_values.float(), moving_mask)
        self.local_cost_images = ((fixed, moving), (moving, fixed))

    def _maybe_mask_values(self, values, mask):
        """mask values only when DeepMI's value-mask policy enables it."""
        if self.zero_outside_mask:
            return values * mask.to(values.dtype)
        return values

    def local_costs(
        self,
        direction_index,
        fixed,
        moving,
        displacement,
        sampling_spacing,
    ):
        """score DeepMI patch pairs on a regular displaced control grid."""
        fixed_values = mapping_values(fixed)
        moving_values = mapping_values(moving)
        assert fixed_values.shape == moving_values.shape
        assert fixed_values.ndim == 5 and fixed_values.shape[0] == 1
        assert len(displacement) == 3
        assert sampling_spacing > 0
        fixed_model, moving_model = self.local_cost_images[direction_index]
        assert fixed_model.shape == fixed_values.shape
        assert moving_model.shape == moving_values.shape
        spatial_shape = tuple(int(value) for value in fixed_values.shape[2:])
        assert all(size % sampling_spacing == 0 for size in spatial_shape)
        assert all(value % sampling_spacing == 0 for value in displacement)
        patch_size = tuple(int(value) for value in self.metric_cfg.patch_size)
        assert len(patch_size) == 3
        batch_size = int(self.metric_cfg.patch_batch_size)
        assert batch_size > 0
        grid_key = (spatial_shape, sampling_spacing)
        if grid_key not in self.local_cost_grid_cache:
            self.local_cost_grid_cache[grid_key] = _control_grid_patch_slices(
                spatial_shape=spatial_shape,
                patch_size=patch_size,
                sampling_spacing=sampling_spacing,
            )
        control_shape, fixed_slices = self.local_cost_grid_cache[grid_key]
        moving_slices = _displaced_patch_slices(fixed_slices, displacement)

        fixed_embeddings = None
        embedding_cache_key = (direction_index, grid_key)
        if self.model.architecture in EMBEDDING_ARCHITECTURES:
            if embedding_cache_key not in self.local_cost_embedding_cache:
                embeddings = []
                with torch.no_grad():
                    for start in range(0, len(fixed_slices), batch_size):
                        fixed_batch = self._patch_grid_from_slices(
                            image=fixed_model,
                            patch_slices=fixed_slices[start : start + batch_size],
                            patch_size=patch_size,
                        )
                        embeddings.append(self._embedding(fixed_batch).detach())
                self.local_cost_embedding_cache[embedding_cache_key] = torch.cat(
                    embeddings,
                    dim=0,
                )
            fixed_embeddings = self.local_cost_embedding_cache[embedding_cache_key]

            moving_center_keys = [
                tuple(axis_slice.start for axis_slice in patch)
                for patch in moving_slices
            ]
            moving_cache_key = (direction_index, grid_key)
            if moving_cache_key not in self.local_cost_moving_embeddings_by_center:
                self.local_cost_moving_embeddings_by_center[moving_cache_key] = {}
            moving_embeddings_by_center = (
                self.local_cost_moving_embeddings_by_center[moving_cache_key]
            )
            missing_centers = [
                (center_key, patch)
                for center_key, patch in zip(moving_center_keys, moving_slices)
                if center_key not in moving_embeddings_by_center
            ]
            with torch.no_grad():
                for start in range(0, len(missing_centers), batch_size):
                    missing_batch = missing_centers[start : start + batch_size]
                    moving_batch = self._patch_grid_from_slices(
                        image=moving_model,
                        patch_slices=[patch for _, patch in missing_batch],
                        patch_size=patch_size,
                    )
                    missing_embeddings = self._embedding(moving_batch).detach()
                    for (center_key, _), embedding in zip(
                        missing_batch,
                        missing_embeddings,
                    ):
                        moving_embeddings_by_center[center_key] = embedding.unsqueeze(0)
            moving_embeddings = torch.cat(
                [moving_embeddings_by_center[key] for key in moving_center_keys],
                dim=0,
            )
            return self._embedding_costs(
                fixed_emb=fixed_embeddings,
                moving_emb=moving_embeddings,
            ).reshape(control_shape)

        costs = []
        with torch.no_grad():
            for start in range(0, len(moving_slices), batch_size):
                batch_moving_slices = moving_slices[start : start + batch_size]
                moving_batch = self._patch_grid_from_slices(
                    image=moving_model,
                    patch_slices=batch_moving_slices,
                    patch_size=patch_size,
                )
                fixed_batch = self._patch_grid_from_slices(
                    image=fixed_model,
                    patch_slices=fixed_slices[
                        start : start + len(batch_moving_slices)
                    ],
                    patch_size=patch_size,
                )
                costs.append(
                    self._patch_costs(
                        fixed_patch=fixed_batch,
                        moving_patch=moving_batch,
                    )
                )
        return torch.cat(costs).reshape(control_shape)

    def _initialize_fixed_channel_cache(
        self,
        fixed,
        fixed_mask,
        cache_key,
        random_seed,
    ):
        patch_size = tuple(int(v) for v in self.metric_cfg.patch_size)
        spatial_shape = tuple(int(v) for v in fixed.shape[2:])
        loss_mode = self.metric_cfg.loss_mode
        sampling_mode = self.metric_cfg.sliding_window.sampling_mode
        cache = {
            "spatial_shape": spatial_shape,
            "next_phase_index": 0,
            "loss_mode": loss_mode,
            "fixed": fixed.detach(),
            "fixed_mask": fixed_mask.detach(),
        }
        if loss_mode == "sliding_window":
            cache["sampling_mode"] = sampling_mode
            if sampling_mode == "jitter":
                cache["base_patch_slices"] = self._patch_grid_slices(
                    spatial_shape=spatial_shape,
                    patch_size=patch_size,
                )
            else:
                patch_phases = self._patch_grid_phases(
                    spatial_shape=spatial_shape,
                    patch_size=patch_size,
                )
                patch_phases = [
                    self._filter_patch_slices(
                        patch_slices=patch_slices,
                        valid_mask=fixed_mask,
                        patch_size=patch_size,
                    )
                    for patch_slices in patch_phases
                ]
                cache["patch_phases"] = self._build_patch_phases(
                    patch_phases=patch_phases,
                    batch_size=int(self.metric_cfg.patch_batch_size),
                )
        elif loss_mode not in ("random_patches", "resize"):
            raise ValueError(f"Unsupported DeepMI registration loss_mode: {loss_mode}")
        uses_lazy_cache = loss_mode == "random_patches" or (
            loss_mode == "sliding_window" and sampling_mode == "jitter"
        )
        if uses_lazy_cache:
            if random_seed is None:
                random_seed = int(torch.randint(0, 2**31, ()).item())
            cache["random_seed"] = random_seed
            cache["fixed_embeddings_by_center"] = {}
        if self.model.architecture in EMBEDDING_ARCHITECTURES:
            if loss_mode == "resize":
                with torch.no_grad():
                    cache["embeddings"] = self._embedding(self._model_patch(fixed)).detach()
            elif loss_mode == "sliding_window" and not uses_lazy_cache:
                with torch.no_grad():
                    for phase in cache["patch_phases"]:
                        fixed_embeddings = []
                        for _, batch_slices, _, _ in phase["patch_batches"]:
                            fixed_batch = self._patch_grid_from_slices(
                                image=fixed,
                                patch_slices=batch_slices,
                                patch_size=patch_size,
                            )
                            fixed_embeddings.append(
                                self._embedding(fixed_batch).detach()
                            )
                        phase["embeddings"] = torch.cat(fixed_embeddings, dim=0)
            elif not uses_lazy_cache:
                raise ValueError(
                    f"Unsupported DeepMI registration loss_mode: "
                    f"{loss_mode}"
                )
        self.fixed_cache[cache_key] = cache

    def initialize_fixed_cache(self, fixed, cache_key=0):
        fixed_values, fixed_mask = mapping_values_and_mask(fixed)
        fixed_values = select_mapping_channels(
            fixed_values,
            self.channel_mode,
        )
        fixed_values = self._maybe_mask_values(
            fixed_values,
            fixed_mask,
        )
        random_seed = None
        loss_mode = self.metric_cfg.loss_mode
        sampling_mode = self.metric_cfg.sliding_window.sampling_mode
        if loss_mode == "random_patches" or (
            loss_mode == "sliding_window" and sampling_mode == "jitter"
        ):
            random_seed = int(torch.randint(0, 2**31, ()).item())
        for channel_index in range(fixed_values.shape[1]):
            fixed_channel = fixed_values[:, channel_index : channel_index + 1]
            channel_cache_key = (
                cache_key
                if fixed_values.shape[1] == 1
                else (cache_key, channel_index)
            )
            self._initialize_fixed_channel_cache(
                fixed=fixed_channel,
                fixed_mask=fixed_mask,
                cache_key=channel_cache_key,
                random_seed=random_seed,
            )

    def _loss_values(
        self,
        fixed,
        warped_moving,
        valid_mask,
        cache_key,
        visualization_dir,
    ):
        loss_mode = self.metric_cfg.loss_mode
        if loss_mode == "resize":
            return self._resize_loss(
                fixed=fixed,
                warped_moving=warped_moving,
                valid_mask=valid_mask,
                cache_key=cache_key,
                visualization_dir=visualization_dir,
            )
        if loss_mode in ("sliding_window", "random_patches"):
            return self._patch_aggregate_loss(
                fixed=fixed,
                warped_moving=warped_moving,
                valid_mask=valid_mask,
                cache_key=cache_key,
                visualization_dir=visualization_dir,
            )
        raise ValueError(f"Unsupported DeepMI registration loss_mode: {loss_mode}")

    def _loss_values_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        valid_mask=None,
        visualization_dir=None,
    ):
        assert valid_mask is not None
        loss_mode = self.metric_cfg.loss_mode
        if loss_mode in ("sliding_window", "random_patches"):
            return self._patch_aggregate_loss_and_backward(
                fixed=fixed,
                warped_moving=warped_moving,
                valid_mask=valid_mask,
                weight=weight,
                cache_key=cache_key,
                retain_graph=retain_graph,
                visualization_dir=visualization_dir,
            )
        loss, patch_count = self._resize_loss(
            fixed=fixed,
            warped_moving=warped_moving,
            valid_mask=valid_mask,
            cache_key=cache_key,
            visualization_dir=visualization_dir,
        )
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach(), patch_count

    def _mapping_loss(
        self,
        fixed,
        warped_moving,
        cache_key,
        backward,
        weight,
        retain_graph,
        visualization_dir,
    ):
        (
            fixed_values,
            moving_values,
            fixed_mask,
            warped_moving_mask,
            valid_mask,
        ) = sample_image_pair_and_masks(
            fixed,
            warped_moving,
            self.channel_mode,
        )
        if visualization_dir is not None:
            save_deepmi_stage_images(
                visualization_dir=visualization_dir,
                fixed=fixed_values,
                warped_moving=moving_values,
                fixed_mask=fixed_mask,
                warped_moving_mask=warped_moving_mask,
                spacing_xyz=fixed.coordinate_system.grid_spacing_cpu(),
            )
        channel_losses = []
        channel_patch_counts = []
        n_channels = fixed_values.shape[1]
        for channel_index in range(n_channels):
            fixed_channel = None
            if self.model.architecture == "paired_channel":
                fixed_channel = fixed_values[
                    :, channel_index : channel_index + 1
                ]
                fixed_channel = self._maybe_mask_values(
                    fixed_channel,
                    valid_mask,
                )
            moving_channel = moving_values[
                :, channel_index : channel_index + 1
            ]
            moving_channel = self._maybe_mask_values(
                moving_channel,
                valid_mask,
            )
            channel_cache_key = (
                cache_key if n_channels == 1 else (cache_key, channel_index)
            )
            channel_visualization_dir = (
                visualization_dir if channel_index == 0 else None
            )
            if backward:
                channel_loss, patch_count = self._loss_values_and_backward(
                    fixed=fixed_channel,
                    warped_moving=moving_channel,
                    valid_mask=valid_mask,
                    weight=weight / n_channels,
                    cache_key=channel_cache_key,
                    retain_graph=retain_graph or channel_index + 1 < n_channels,
                    visualization_dir=channel_visualization_dir,
                )
            else:
                channel_loss, patch_count = self._loss_values(
                    fixed=fixed_channel,
                    warped_moving=moving_channel,
                    valid_mask=valid_mask,
                    cache_key=channel_cache_key,
                    visualization_dir=channel_visualization_dir,
                )
            channel_losses.append(channel_loss)
            channel_patch_counts.append(patch_count)
        loss = torch.stack(channel_losses).mean()
        if visualization_dir is not None:
            write_json(
                visualization_dir / "sampling.json",
                {
                    "patch_count": sum(channel_patch_counts)
                    / len(channel_patch_counts)
                },
            )
        return loss

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=0,
        visualization_dir=None,
    ):
        return self._mapping_loss(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
            backward=False,
            weight=1.0,
            retain_graph=False,
            visualization_dir=visualization_dir,
        )

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        visualization_dir=None,
    ):
        return self._mapping_loss(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
            backward=True,
            weight=weight,
            retain_graph=retain_graph,
            visualization_dir=visualization_dir,
        )

    def _resize_loss(
        self,
        fixed,
        warped_moving,
        valid_mask,
        cache_key,
        visualization_dir,
    ):
        moving_patch = self._model_patch(warped_moving)
        if self.model.architecture in EMBEDDING_ARCHITECTURES:
            self._validate_fixed_cache(
                spatial_shape=warped_moving.shape[2:],
                cache_key=cache_key,
            )
            moving_emb = self._embedding(moving_patch)
            loss = self._embedding_loss(
                fixed_emb=self.fixed_cache[cache_key]["embeddings"],
                moving_emb=moving_emb,
            )
            fixed_patch = self._model_patch(self.fixed_cache[cache_key]["fixed"])
        else:
            fixed_patch = self._model_patch(fixed)
            loss = self._patch_loss(
                fixed_patch=fixed_patch,
                moving_patch=moving_patch,
            )
        if visualization_dir is not None:
            valid_patch = F.interpolate(
                valid_mask.float(),
                size=tuple(int(v) for v in self.metric_cfg.patch_size),
                mode="nearest",
            ).bool()
            save_deepmi_patch_pairs(
                visualization_dir=visualization_dir,
                fixed_patches=fixed_patch,
                moving_patches=moving_patch,
                valid_mask_patches=valid_patch,
                patch_slices=[
                    tuple(
                        slice(0, int(size))
                        for size in warped_moving.shape[2:]
                    )
                ],
            )
        return loss, 1

    def _patch_aggregate_loss(
        self,
        fixed,
        warped_moving,
        valid_mask,
        cache_key,
        visualization_dir,
    ):
        loss = warped_moving.new_tensor(0.0)
        patch_count = 0
        batch_losses = self._patch_aggregate_batch_losses(
            fixed=fixed,
            warped_moving=warped_moving,
            valid_mask=valid_mask,
            cache_key=cache_key,
            visualization_dir=visualization_dir,
        )
        for batch_loss, batch_weight, _, batch_patch_count in batch_losses:
            loss = loss + batch_loss * batch_weight
            patch_count += batch_patch_count
        return loss, patch_count

    def _patch_aggregate_loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight,
        cache_key,
        retain_graph,
        valid_mask,
        visualization_dir,
    ):
        detached_loss = warped_moving.new_tensor(0.0)
        patch_count = 0
        for (
            batch_loss,
            batch_weight,
            is_last_batch,
            batch_patch_count,
        ) in self._patch_aggregate_batch_losses(
            fixed=fixed,
            warped_moving=warped_moving,
            valid_mask=valid_mask,
            cache_key=cache_key,
            visualization_dir=visualization_dir,
        ):
            (weight * batch_weight * batch_loss).backward(
                retain_graph=retain_graph or not is_last_batch
            )
            detached_loss = detached_loss + batch_loss.detach() * batch_weight
            patch_count += batch_patch_count
        return detached_loss, patch_count

    def _patch_aggregate_batch_losses(
        self,
        fixed,
        warped_moving,
        valid_mask,
        cache_key,
        visualization_dir,
    ):
        if fixed is not None:
            assert fixed.shape == warped_moving.shape, "local patch images must match"
        patch_size = tuple(int(v) for v in self.metric_cfg.patch_size)
        self._validate_fixed_cache(
            spatial_shape=warped_moving.shape[2:],
            cache_key=cache_key,
        )
        cache = self.fixed_cache[cache_key]
        if cache["loss_mode"] == "random_patches":
            patch_slices = self._random_patch_grid_slices(
                spatial_shape=cache["spatial_shape"],
                patch_size=patch_size,
                random_seed=cache["random_seed"] + cache["next_phase_index"],
            )
            patch_slices = self._filter_patch_slices(
                patch_slices=patch_slices,
                valid_mask=valid_mask,
                patch_size=patch_size,
            )
            phase = self._build_patch_phases(
                patch_phases=[patch_slices],
                batch_size=int(self.metric_cfg.patch_batch_size),
            )[0]
        elif cache["sampling_mode"] == "jitter":
            patch_slices = self._jitter_patch_grid_slices(
                base_patch_slices=cache["base_patch_slices"],
                random_seed=cache["random_seed"] + cache["next_phase_index"],
            )
            patch_slices = self._filter_patch_slices(
                patch_slices=patch_slices,
                valid_mask=valid_mask,
                patch_size=patch_size,
            )
            phase = self._build_patch_phases(
                patch_phases=[patch_slices],
                batch_size=int(self.metric_cfg.patch_batch_size),
            )[0]
        else:
            phase_index = cache["next_phase_index"] % len(cache["patch_phases"])
            cached_phases = cache["patch_phases"]
            filtered_patch_phases = [
                self._filter_patch_slices(
                    patch_slices=cached_phase["patch_slices"],
                    valid_mask=valid_mask,
                    patch_size=patch_size,
                )
                for cached_phase in cached_phases
            ]
            phases = self._build_patch_phases(
                patch_phases=filtered_patch_phases,
                batch_size=int(self.metric_cfg.patch_batch_size),
            )
            phase = phases[phase_index]
            assert len(phase["patch_slices"]) > 0, (
                "DeepMI mask filtering must retain a patch in the active phase"
            )
            cached_phase = cached_phases[phase_index]
            patch_slices = phase["patch_slices"]
            if "embeddings" in cached_phase:
                indices_by_patch = {
                    patch: index
                    for index, patch in enumerate(cached_phase["patch_slices"])
                }
                phase["embeddings"] = cached_phase["embeddings"][
                    [indices_by_patch[patch] for patch in patch_slices]
                ]
        cache["next_phase_index"] += 1
        if visualization_dir is not None:
            assert int(self.metric_cfg.visualization.n_patch_pairs) > 0
            n_patch_pairs = min(
                int(self.metric_cfg.visualization.n_patch_pairs),
                len(phase["patch_slices"]),
            )
            selected_slices = Random(
                int(self.metric_cfg.visualization.random_seed)
            ).sample(phase["patch_slices"], k=n_patch_pairs)
            fixed_source = cache["fixed"] if fixed is None else fixed
            save_deepmi_patch_pairs(
                visualization_dir=visualization_dir,
                fixed_patches=self._patch_grid_from_slices(
                    image=fixed_source,
                    patch_slices=selected_slices,
                    patch_size=patch_size,
                ),
                moving_patches=self._patch_grid_from_slices(
                    image=warped_moving,
                    patch_slices=selected_slices,
                    patch_size=patch_size,
                ),
                valid_mask_patches=self._patch_grid_from_slices(
                    image=valid_mask,
                    patch_slices=selected_slices,
                    patch_size=patch_size,
                ),
                patch_slices=selected_slices,
            )
        for start, batch_slices, batch_weight, is_last_batch in phase["patch_batches"]:
            if self.model.architecture in EMBEDDING_ARCHITECTURES:
                if "embeddings" in phase:
                    fixed_emb = phase["embeddings"][
                        start : start + len(batch_slices)
                    ]
                else:
                    center_keys = [
                        tuple(
                            axis_slice.start + patch_size_value // 2
                            for axis_slice, patch_size_value in zip(
                                patch,
                                patch_size,
                            )
                        )
                        for patch in batch_slices
                    ]
                    fixed_embeddings_by_center = cache[
                        "fixed_embeddings_by_center"
                    ]
                    missing_by_center = {
                        center_key: patch
                        for center_key, patch in zip(center_keys, batch_slices)
                        if center_key not in fixed_embeddings_by_center
                    }
                    if missing_by_center:
                        fixed_batch = self._patch_grid_from_slices(
                            image=cache["fixed"],
                            patch_slices=list(missing_by_center.values()),
                            patch_size=patch_size,
                        )
                        with torch.no_grad():
                            missing_embeddings = self._embedding(fixed_batch).detach()
                        del fixed_batch
                        for center_key, embedding in zip(
                            missing_by_center,
                            missing_embeddings,
                        ):
                            fixed_embeddings_by_center[center_key] = (
                                embedding.unsqueeze(0)
                            )
                    fixed_emb = torch.cat(
                        [fixed_embeddings_by_center[key] for key in center_keys],
                        dim=0,
                    )
                moving_batch = self._patch_grid_from_slices(
                    image=warped_moving,
                    patch_slices=batch_slices,
                    patch_size=patch_size,
                )
                moving_emb = self._embedding(moving_batch)
                batch_loss = self._embedding_loss(
                    fixed_emb=fixed_emb,
                    moving_emb=moving_emb,
                )
            else:
                assert fixed is not None, "paired-channel DeepMI needs fixed image patches"
                moving_batch = self._patch_grid_from_slices(
                    image=warped_moving,
                    patch_slices=batch_slices,
                    patch_size=patch_size,
                )
                fixed_batch = self._patch_grid_from_slices(
                    image=fixed,
                    patch_slices=batch_slices,
                    patch_size=patch_size,
                )
                batch_loss = self._patch_loss(
                    fixed_patch=fixed_batch,
                    moving_patch=moving_batch,
                )
            yield (
                batch_loss,
                batch_weight * phase["objective_scale"],
                is_last_batch,
                len(batch_slices),
            )

    def _patch_loss(self, fixed_patch, moving_patch):
        return self._patch_costs(
            fixed_patch=fixed_patch,
            moving_patch=moving_patch,
        ).mean()

    def _patch_costs(self, fixed_patch, moving_patch):
        architecture = self.model.architecture
        if architecture in EMBEDDING_ARCHITECTURES:
            fixed_emb, moving_emb = self.model.encode_multiple([fixed_patch, moving_patch])
            return self._embedding_costs(fixed_emb=fixed_emb, moving_emb=moving_emb)
        if architecture == "paired_channel":
            probabilities = self.model.discriminate(fixed_patch, moving_patch)
            assert probabilities.numel() == fixed_patch.shape[0]
            return -probabilities.reshape(fixed_patch.shape[0])
        raise ValueError(f"Unsupported discriminator architecture: {architecture}")

    def _embedding(self, patch):
        return self.model.encode(patch)

    def _embedding_loss(self, fixed_emb, moving_emb):
        return self._embedding_costs(fixed_emb=fixed_emb, moving_emb=moving_emb).mean()

    def _embedding_costs(self, fixed_emb, moving_emb):
        if self.embedding_score == "cosine":
            fixed_emb = F.normalize(fixed_emb, dim=1)
            moving_emb = F.normalize(moving_emb, dim=1)
            return -(fixed_emb * moving_emb).sum(dim=1)
        probabilities = self.model.discriminate(fixed_emb, moving_emb)
        assert probabilities.numel() == fixed_emb.shape[0]
        return -probabilities.reshape(fixed_emb.shape[0])

    def _validate_fixed_cache(self, spatial_shape, cache_key):
        assert cache_key in self.fixed_cache, "DeepMI fixed cache must be initialized"
        assert tuple(int(v) for v in spatial_shape) == self.fixed_cache[cache_key][
            "spatial_shape"
        ], "DeepMI fixed cache shape must match the current fixed image"

    def _model_patch(self, image):
        patch_size = tuple(int(v) for v in self.metric_cfg.patch_size)
        return F.interpolate(
            image,
            size=patch_size,
            mode="trilinear",
            align_corners=True,
        )

    def _patch_grid_from_slices(self, image, patch_slices, patch_size):
        assert image.ndim == 5, "DeepMI registration images must be (b,c,h,w,d)"
        assert image.shape[0] == 1, "DeepMI local aggregation expects one image pair"
        return torch.cat(
            [self._crop_pad_patch(image, slices, patch_size) for slices in patch_slices],
            dim=0,
        )

    def _patch_grid_slices(self, spatial_shape, patch_size):
        stride = tuple(
            int(v) for v in self.metric_cfg.sliding_window.stride
        )
        return self._patch_grid_slices_at_stride(
            spatial_shape=spatial_shape,
            patch_size=patch_size,
            stride=stride,
        )

    def _patch_grid_phases(self, spatial_shape, patch_size):
        """build the patch sets consumed by consecutive metric calls."""
        sliding_window_cfg = self.metric_cfg.sliding_window
        sampling_mode = sliding_window_cfg.sampling_mode
        assert sampling_mode in ("full", "cyclic_offset"), (
            "cached patch phases require full or cyclic_offset sampling"
        )
        if sampling_mode == "full":
            return [
                self._patch_grid_slices(
                    spatial_shape=spatial_shape,
                    patch_size=patch_size,
                )
            ]
        stride = tuple(int(v) for v in sliding_window_cfg.stride)
        effective_stride = tuple(
            int(v) for v in sliding_window_cfg.cyclic_offset.effective_stride
        )
        assert len(effective_stride) == len(stride), (
            "cyclic effective_stride must match sliding window stride"
        )
        assert all(
            effective_value > 0 and stride_value % effective_value == 0
            for stride_value, effective_value in zip(stride, effective_stride)
        ), "sliding window stride must be divisible by cyclic effective_stride"

        dense_slices = self._patch_grid_slices_at_stride(
            spatial_shape=spatial_shape,
            patch_size=patch_size,
            stride=effective_stride,
        )
        phase_shape = tuple(
            stride_value // effective_value
            for stride_value, effective_value in zip(stride, effective_stride)
        )
        starts_by_axis = [
            sorted({patch_slices[axis].start for patch_slices in dense_slices})
            for axis in range(len(spatial_shape))
        ]
        start_indices = [
            {start: index for index, start in enumerate(axis_starts)}
            for axis_starts in starts_by_axis
        ]
        phases = {
            phase: [] for phase in product(*(range(size) for size in phase_shape))
        }
        for patch_slices in dense_slices:
            phase = tuple(
                start_indices[axis][patch_slices[axis].start] % phase_shape[axis]
                for axis in range(len(spatial_shape))
            )
            phases[phase].append(patch_slices)
        assert all(phases.values()), "each cyclic offset phase must contain at least one patch"
        return list(phases.values())

    def _jitter_patch_grid_slices(
        self,
        base_patch_slices,
        random_seed=None,
    ):
        """jitter every sliding-window patch independently along each axis."""
        stride = tuple(
            int(v) for v in self.metric_cfg.sliding_window.stride
        )
        random = Random(random_seed)
        jittered_patch_slices = []
        for patch_slices in base_patch_slices:
            jittered_axes = []
            for axis_slice, stride_value in zip(patch_slices, stride):
                offset = random.randint(
                    -(stride_value // 2),
                    stride_value // 2,
                )
                jittered_axes.append(
                    slice(
                        axis_slice.start + offset,
                        axis_slice.stop + offset,
                    )
                )
            jittered_patch_slices.append(tuple(jittered_axes))
        return jittered_patch_slices

    def _random_patch_grid_slices(
        self,
        spatial_shape,
        patch_size,
        random_seed=None,
    ):
        """sample unique voxel centers uniformly from the full image grid."""
        coefficient = float(
            self.metric_cfg.random_patches.patch_count_coefficient
        )
        assert coefficient > 0.0, "random patch_count_coefficient must be positive"
        dense_patch_count = len(
            dense_patch_slices(
                image_size=spatial_shape,
                patch_size=patch_size,
                scan_interval=patch_size,
                return_slice=True,
            )
        )
        n_patches = round(coefficient * dense_patch_count)
        n_voxels = prod(spatial_shape)
        assert n_patches <= n_voxels, (
            "random patch count must not exceed the number of voxel centers"
        )
        flat_centers = (
            sample(range(n_voxels), k=n_patches)
            if random_seed is None
            else Random(random_seed).sample(range(n_voxels), k=n_patches)
        )
        centers = []
        for flat_center in flat_centers:
            remaining = flat_center
            center = []
            for spatial_size in reversed(spatial_shape):
                center.append(remaining % spatial_size)
                remaining //= spatial_size
            centers.append(tuple(reversed(center)))
        return [
            tuple(
                slice(
                    center - patch_size_value // 2,
                    center - patch_size_value // 2 + patch_size_value,
                )
                for center, patch_size_value in zip(patch_center, patch_size)
            )
            for patch_center in centers
        ]

    def _build_patch_phases(self, patch_phases, batch_size):
        n_patches = sum(len(patch_slices) for patch_slices in patch_phases)
        assert n_patches > 0, "DeepMI mask filtering must retain at least one patch"
        phases = []
        for patch_slices in patch_phases:
            patch_batches = []
            for start in range(0, len(patch_slices), batch_size):
                batch_slices = patch_slices[start : start + batch_size]
                patch_batches.append(
                    (
                        start,
                        batch_slices,
                        len(batch_slices) / len(patch_slices),
                        start + batch_size >= len(patch_slices),
                    )
                )
            phases.append(
                {
                    "patch_slices": patch_slices,
                    "patch_batches": patch_batches,
                    "objective_scale": len(patch_phases)
                    * len(patch_slices)
                    / n_patches,
                }
            )
        return phases

    def _filter_patch_slices(self, patch_slices, valid_mask, patch_size):
        """keep patches with enough support in the supplied validity mask."""
        minimum_fraction = float(self.metric_cfg.minimum_mask_fraction)
        assert 0.0 <= minimum_fraction <= 1.0
        if minimum_fraction == 0.0:
            return patch_slices
        batch_size = int(self.metric_cfg.patch_batch_size)
        kept_slices = []
        valid_fractions = []
        for start in range(0, len(patch_slices), batch_size):
            batch_slices = patch_slices[start : start + batch_size]
            mask_patches = self._patch_grid_from_slices(
                image=valid_mask.float(),
                patch_slices=batch_slices,
                patch_size=patch_size,
            )
            fractions = mask_patches.mean(dim=(1, 2, 3, 4))
            valid_fractions.extend(fractions.tolist())
            kept_slices.extend(
                patch
                for patch, keep in zip(
                    batch_slices,
                    (fractions >= minimum_fraction).tolist(),
                )
                if keep
            )
        if not kept_slices:
            best_index = max(
                range(len(valid_fractions)),
                key=valid_fractions.__getitem__,
            )
            logger.warning(
                f"DeepMI minimum_mask_fraction={minimum_fraction:.3f} rejected "
                f"all {len(patch_slices)} patches; keeping the maximum-validity "
                f"patch with valid_fraction={valid_fractions[best_index]:.3f}"
            )
            return [patch_slices[best_index]]
        return kept_slices

    def _patch_grid_slices_at_stride(self, spatial_shape, patch_size, stride):
        assert len(stride) == len(patch_size), "sliding window stride must match patch size"
        assert all(
            0 < stride_value <= patch_value
            for stride_value, patch_value in zip(stride, patch_size)
        ), "sliding window stride must be positive and no larger than its patch dimension"
        include_edge_patches = (
            self.metric_cfg.sliding_window.include_edge_patches
        )
        if include_edge_patches:
            return dense_patch_slices(
                image_size=spatial_shape,
                patch_size=patch_size,
                scan_interval=stride,
            )
        return list(
            iter_patch_slices(
                image_size=spatial_shape,
                patch_size=patch_size,
                start_pos=(0, 0, 0),
                overlap=tuple(
                    1.0 - stride_value / patch_value
                    for stride_value, patch_value in zip(stride, patch_size)
                ),
                padded=False,
            )
        )

    def _crop_pad_patch(self, image, patch_slices, patch_size):
        crop_slices = []
        padding = []
        for spatial_size, patch_slice, patch_size_value in zip(
            image.shape[2:],
            patch_slices,
            patch_size,
        ):
            crop_start = max(patch_slice.start, 0)
            crop_stop = min(patch_slice.stop, spatial_size)
            if crop_start >= crop_stop:
                return image.new_zeros(
                    (image.shape[0], image.shape[1], *patch_size),
                )
            crop_slices.append(slice(crop_start, crop_stop))
            pad_before = crop_start - patch_slice.start
            pad_after = patch_size_value - (crop_stop - crop_start) - pad_before
            assert pad_after >= 0, "patch slice must not exceed patch_size"
            padding.append(
                (
                    pad_before,
                    pad_after,
                )
            )
        crop = image[(slice(None), slice(None), *crop_slices)]
        if any(pad_before > 0 or pad_after > 0 for pad_before, pad_after in padding):
            crop = F.pad(
                crop,
                (
                    padding[2][0],
                    padding[2][1],
                    padding[1][0],
                    padding[1][1],
                    padding[0][0],
                    padding[0][1],
                ),
            )
        assert tuple(crop.shape[2:]) == tuple(patch_size), "patch shape must match patch_size"
        return crop
