from monai.data.utils import dense_patch_slices, iter_patch_slices
import torch
import torch.nn.functional as F

from eval.registration.metrics.interface import RegistrationMetric, metric_channel_mode

EMBEDDING_ARCHITECTURES = ["shared_embedding", "mlp_head", "clip", "siglip"]
SYMMETRIC_ARCHITECTURES = ["shared_embedding", "clip", "siglip"]


class DeepMIMetric(RegistrationMetric):
    name = "deepmi"

    def __init__(self, cfg, model):
        assert model is not None, "deepmi registration metric requires a checkpoint model"
        self.cfg = cfg
        self.model = model
        self.channel_mode = metric_channel_mode(cfg)
        self.embedding_score = cfg.eval.registration.metric.embedding_score
        assert self.embedding_score in [
            "cosine",
            "p_joint",
        ], "DeepMI embedding_score must be cosine or p_joint"
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.is_symmetric = self.model.architecture in SYMMETRIC_ARCHITECTURES
        self.fixed_cache = {}
        self.fixed_mapping_masks = {}

    def init_fixed(self, fixed, cache_key=0):
        patch_size = tuple(int(v) for v in self.cfg.eval.registration.metric.patch_size)
        spatial_shape = tuple(int(v) for v in fixed.shape[2:])
        cache = {"spatial_shape": spatial_shape}
        if self.cfg.eval.registration.metric.loss_mode == "sliding_window":
            cache["patch_slices"] = self._patch_grid_slices(
                spatial_shape=spatial_shape,
                patch_size=patch_size,
            )
            patch_slices = cache["patch_slices"]
            batch_size = int(self.cfg.eval.registration.metric.sliding_window.batch_size)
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
            cache["patch_batches"] = patch_batches
        if self.model.architecture in EMBEDDING_ARCHITECTURES:
            if self.cfg.eval.registration.metric.loss_mode == "resize":
                with torch.no_grad():
                    cache["embeddings"] = self._embedding(self._model_patch(fixed)).detach()
            elif self.cfg.eval.registration.metric.loss_mode == "sliding_window":
                fixed_embeddings = []
                with torch.no_grad():
                    for _, batch_slices, _, _ in cache["patch_batches"]:
                        fixed_batch = self._patch_grid_from_slices(
                            image=fixed,
                            patch_slices=batch_slices,
                            patch_size=patch_size,
                        )
                        fixed_embeddings.append(self._embedding(fixed_batch).detach())
                cache["embeddings"] = torch.cat(fixed_embeddings, dim=0)
            else:
                raise ValueError(
                    f"Unsupported DeepMI registration loss_mode: "
                    f"{self.cfg.eval.registration.metric.loss_mode}"
                )
        self.fixed_cache[cache_key] = cache

    def init_fixed_from_mapping(self, direction_index, reference_initialized):
        reference_values, reference_mask = reference_initialized.sample().generate()
        assert reference_mask is not None, "sampled metric mappings must carry a mask"
        reference_mask = reference_mask[:, :1]
        reference_values = self._selected_mapping_channels(reference_values)
        self.fixed_mapping_masks[direction_index] = reference_mask
        for channel_index in range(reference_values.shape[1]):
            fixed = reference_values[:, channel_index : channel_index + 1]
            fixed = fixed * reference_mask.to(reference_values.dtype)
            self.init_fixed(
                fixed=fixed,
                cache_key=(direction_index, channel_index),
            )

    def loss(self, fixed, warped_moving):
        loss_mode = self.cfg.eval.registration.metric.loss_mode
        if loss_mode == "resize":
            return self._resize_loss(
                fixed=fixed,
                warped_moving=warped_moving,
                cache_key=0,
            )
        if loss_mode == "sliding_window":
            return self._sliding_window_loss(
                fixed=fixed,
                warped_moving=warped_moving,
                cache_key=0,
            )
        raise ValueError(f"Unsupported DeepMI registration loss_mode: {loss_mode}")

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
    ):
        loss_mode = self.cfg.eval.registration.metric.loss_mode
        if loss_mode == "sliding_window":
            return self._sliding_window_loss_and_backward(
                fixed=fixed,
                warped_moving=warped_moving,
                weight=weight,
                cache_key=cache_key,
                retain_graph=retain_graph,
            )
        loss = self._resize_loss(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
        )
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach()

    def sampled_masked_loss_and_backward(
        self,
        direction_index,
        reference_initialized,
        registered_moving,
        reference_image_parameters,
        similarity_coordinates,
        weight,
        retain_graph,
    ):
        _ = reference_image_parameters, similarity_coordinates
        reference_values, _ = reference_initialized.sample().generate()
        registered_values, registered_mask = registered_moving.sample().generate()
        assert registered_mask is not None, "sampled metric mappings must carry a mask"
        valid_mask = self.fixed_mapping_masks[direction_index] & registered_mask[:, :1]
        reference_values = self._selected_mapping_channels(reference_values)
        registered_values = self._selected_mapping_channels(registered_values)
        channel_losses = []
        n_channels = reference_values.shape[1]
        for channel_index in range(n_channels):
            fixed = None
            if self.model.architecture == "paired_channel":
                fixed = reference_values[:, channel_index : channel_index + 1]
                fixed = fixed * valid_mask.to(reference_values.dtype)
            warped_moving = registered_values[:, channel_index : channel_index + 1]
            warped_moving = warped_moving * valid_mask.to(registered_values.dtype)
            channel_losses.append(
                self.loss_and_backward(
                    fixed=fixed,
                    warped_moving=warped_moving,
                    weight=weight / n_channels,
                    cache_key=(direction_index, channel_index),
                    retain_graph=retain_graph or channel_index + 1 < n_channels,
                )
            )
        return torch.stack(channel_losses).mean()

    def _resize_loss(self, fixed, warped_moving, cache_key):
        moving_patch = self._model_patch(warped_moving)
        if self.model.architecture in EMBEDDING_ARCHITECTURES:
            self._validate_fixed_cache(
                spatial_shape=warped_moving.shape[2:],
                cache_key=cache_key,
            )
            moving_emb = self._embedding(moving_patch)
            return self._embedding_loss(
                fixed_emb=self.fixed_cache[cache_key]["embeddings"],
                moving_emb=moving_emb,
            )
        fixed_patch = self._model_patch(fixed)
        return self._patch_loss(fixed_patch=fixed_patch, moving_patch=moving_patch)

    def _sliding_window_loss(self, fixed, warped_moving, cache_key):
        loss = warped_moving.new_tensor(0.0)
        for batch_loss, batch_weight, _ in self._sliding_window_batch_losses(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
        ):
            loss = loss + batch_loss * batch_weight
        return loss

    def _sliding_window_loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight,
        cache_key,
        retain_graph,
    ):
        detached_loss = warped_moving.new_tensor(0.0)
        for batch_loss, batch_weight, is_last_batch in self._sliding_window_batch_losses(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
        ):
            (weight * batch_weight * batch_loss).backward(
                retain_graph=retain_graph or not is_last_batch
            )
            detached_loss = detached_loss + batch_loss.detach() * batch_weight
        return detached_loss

    def _sliding_window_batch_losses(self, fixed, warped_moving, cache_key):
        if fixed is not None:
            assert fixed.shape == warped_moving.shape, "sliding window images must match"
        patch_size = tuple(int(v) for v in self.cfg.eval.registration.metric.patch_size)
        self._validate_fixed_cache(
            spatial_shape=warped_moving.shape[2:],
            cache_key=cache_key,
        )
        for start, batch_slices, batch_weight, is_last_batch in self.fixed_cache[
            cache_key
        ]["patch_batches"]:
            moving_batch = self._patch_grid_from_slices(
                image=warped_moving,
                patch_slices=batch_slices,
                patch_size=patch_size,
            )
            if self.model.architecture in EMBEDDING_ARCHITECTURES:
                moving_emb = self._embedding(moving_batch)
                batch_loss = self._embedding_loss(
                    fixed_emb=self.fixed_cache[cache_key]["embeddings"][
                        start : start + len(batch_slices)
                    ],
                    moving_emb=moving_emb,
                )
            else:
                assert fixed is not None, "paired-channel DeepMI needs fixed image patches"
                fixed_batch = self._patch_grid_from_slices(
                    image=fixed,
                    patch_slices=batch_slices,
                    patch_size=patch_size,
                )
                batch_loss = self._patch_loss(
                    fixed_patch=fixed_batch,
                    moving_patch=moving_batch,
                )
            yield batch_loss, batch_weight, is_last_batch

    def _patch_loss(self, fixed_patch, moving_patch):
        architecture = self.model.architecture
        if architecture in EMBEDDING_ARCHITECTURES:
            fixed_emb, moving_emb = self.model.encode_multiple([fixed_patch, moving_patch])
            return self._embedding_loss(fixed_emb=fixed_emb, moving_emb=moving_emb)
        if architecture == "paired_channel":
            return -self.model.discriminate(fixed_patch, moving_patch).mean()
        raise ValueError(f"Unsupported discriminator architecture: {architecture}")

    def _embedding(self, patch):
        return self.model.encode(patch)

    def _embedding_loss(self, fixed_emb, moving_emb):
        if self.embedding_score == "cosine":
            fixed_emb = F.normalize(fixed_emb, dim=1)
            moving_emb = F.normalize(moving_emb, dim=1)
            return -(fixed_emb * moving_emb).sum(dim=1).mean()
        return -self.model.discriminate(fixed_emb, moving_emb).mean()

    def _validate_fixed_cache(self, spatial_shape, cache_key):
        assert cache_key in self.fixed_cache, "DeepMI fixed cache must be initialized"
        assert tuple(int(v) for v in spatial_shape) == self.fixed_cache[cache_key][
            "spatial_shape"
        ], "DeepMI fixed cache shape must match the current fixed image"

    def _model_patch(self, image):
        patch_size = tuple(int(v) for v in self.cfg.eval.registration.metric.patch_size)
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
            int(v) for v in self.cfg.eval.registration.metric.sliding_window.stride
        )
        assert len(stride) == len(patch_size), "sliding window stride must match patch size"
        assert all(
            0 < stride_value <= patch_value
            for stride_value, patch_value in zip(stride, patch_size)
        ), "sliding window stride must be positive and no larger than its patch dimension"
        include_edge_patches = (
            self.cfg.eval.registration.metric.sliding_window.include_edge_patches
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
        crop = image[(slice(None), slice(None), *patch_slices)]
        pad_h = patch_size[0] - crop.shape[2]
        pad_w = patch_size[1] - crop.shape[3]
        pad_d = patch_size[2] - crop.shape[4]
        assert pad_h >= 0 and pad_w >= 0 and pad_d >= 0, "patch crop exceeded patch size"
        if pad_h > 0 or pad_w > 0 or pad_d > 0:
            crop = F.pad(crop, (0, pad_d, 0, pad_w, 0, pad_h))
        assert tuple(crop.shape[2:]) == tuple(patch_size), "patch shape must match patch_size"
        return crop
