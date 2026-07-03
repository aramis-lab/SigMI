from monai.data.utils import dense_patch_slices, iter_patch_slices
import torch
import torch.nn.functional as F

from eval.registration.metrics.interface import RegistrationMetric

EMBEDDING_ARCHITECTURES = ["shared_embedding", "mlp_head", "clip", "siglip"]


class DeepMIMetric(RegistrationMetric):
    name = "deepmi"

    def __init__(self, cfg, model):
        assert model is not None, "deepmi registration metric requires a checkpoint model"
        self.cfg = cfg
        self.model = model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.fixed_local_embeddings = None
        self.fixed_local_hash = None
        self.local_patch_slices = None

    def _refresh_fixed_local_cache(self, fixed):
        fixed_hash = self._fixed_image_hash(fixed)
        if self.fixed_local_hash == fixed_hash:
            return
        patch_size = tuple(int(v) for v in self.cfg.data.processing.patch_size)
        self.local_patch_slices = self._patch_grid_slices(
            spatial_shape=tuple(int(v) for v in fixed.shape[2:]),
            patch_size=patch_size,
        )
        fixed_patches = self._patch_grid_from_slices(
            image=fixed,
            patch_slices=self.local_patch_slices,
            patch_size=patch_size,
        )
        batch_size = int(self.cfg.eval.registration.metric.aggr_local.batch_size)
        fixed_embeddings = []
        with torch.no_grad():
            for start in range(0, fixed_patches.shape[0], batch_size):
                end = min(start + batch_size, fixed_patches.shape[0])
                fixed_embeddings.append(self._embedding(fixed_patches[start:end]))
        self.fixed_local_embeddings = torch.cat(fixed_embeddings, dim=0).detach()
        self.fixed_local_hash = fixed_hash

    def loss(self, fixed, warped_moving):
        loss_mode = self.cfg.eval.registration.metric.loss_mode
        if loss_mode == "resize":
            return self._resize_loss(fixed=fixed, warped_moving=warped_moving)
        if loss_mode == "aggr_local":
            return self._aggr_local_loss(
                fixed=fixed,
                warped_moving=warped_moving,
            )
        raise ValueError(f"Unsupported DeepMI registration loss_mode: {loss_mode}")

    def _resize_loss(self, fixed, warped_moving):
        fixed_patch = self._model_patch(fixed)
        moving_patch = self._model_patch(warped_moving)
        loss = self._patch_loss(fixed_patch=fixed_patch, moving_patch=moving_patch)
        return loss

    def _aggr_local_loss(self, fixed, warped_moving):
        if self.model.architecture in EMBEDDING_ARCHITECTURES:
            self._refresh_fixed_local_cache(fixed=fixed)
            return self._aggr_local_embedding_loss(warped_moving=warped_moving)
        fixed_patches = self._patch_grid(fixed)
        moving_patches = self._patch_grid(warped_moving)
        assert fixed_patches.shape == moving_patches.shape, "local patch grids must match"
        batch_size = int(self.cfg.eval.registration.metric.aggr_local.batch_size)
        losses = []
        weights = []
        for start in range(0, fixed_patches.shape[0], batch_size):
            end = min(start + batch_size, fixed_patches.shape[0])
            fixed_batch = fixed_patches[start:end]
            moving_batch = moving_patches[start:end]
            losses.append(
                self._patch_loss(
                    fixed_patch=fixed_batch,
                    moving_patch=moving_batch,
                )
            )
            weights.append(end - start)
        total_weight = sum(weights)
        loss = sum(loss * weight for loss, weight in zip(losses, weights)) / total_weight
        return loss

    def _aggr_local_embedding_loss(self, warped_moving):
        patch_size = tuple(int(v) for v in self.cfg.data.processing.patch_size)
        moving_patches = self._patch_grid_from_slices(
            image=warped_moving,
            patch_slices=self.local_patch_slices,
            patch_size=patch_size,
        )
        assert moving_patches.shape[0] == self.fixed_local_embeddings.shape[0], (
            "cached fixed patch grid must match moving patch grid"
        )
        batch_size = int(self.cfg.eval.registration.metric.aggr_local.batch_size)
        losses = []
        weights = []
        for start in range(0, moving_patches.shape[0], batch_size):
            end = min(start + batch_size, moving_patches.shape[0])
            fixed_emb = self.fixed_local_embeddings[start:end]
            moving_emb = self._embedding(moving_patches[start:end])
            losses.append(-(fixed_emb * moving_emb).sum(dim=1).mean())
            weights.append(end - start)
        total_weight = sum(weights)
        loss = sum(loss * weight for loss, weight in zip(losses, weights)) / total_weight
        return loss

    def _embedding(self, patch):
        emb = self.model.encode(patch)
        return F.normalize(emb, dim=1)

    def _patch_loss(self, fixed_patch, moving_patch):
        architecture = self.model.architecture
        if architecture in EMBEDDING_ARCHITECTURES:
            fixed_emb, moving_emb = self.model.encode_multiple([fixed_patch, moving_patch])
            fixed_emb = F.normalize(fixed_emb, dim=1)
            moving_emb = F.normalize(moving_emb, dim=1)
            return -(fixed_emb * moving_emb).sum(dim=1).mean()
        if architecture == "paired_channel":
            return -self.model.discriminate(fixed_patch, moving_patch).mean()
        raise ValueError(f"Unsupported discriminator architecture: {architecture}")

    def _model_patch(self, image):
        patch_size = tuple(int(v) for v in self.cfg.data.processing.patch_size)
        return F.interpolate(
            image,
            size=patch_size,
            mode="trilinear",
            align_corners=True,
        )

    def _patch_grid(self, image):
        patch_size = tuple(int(v) for v in self.cfg.data.processing.patch_size)
        patch_slices = self._patch_grid_slices(
            spatial_shape=tuple(int(v) for v in image.shape[2:]),
            patch_size=patch_size,
        )
        return self._patch_grid_from_slices(
            image=image,
            patch_slices=patch_slices,
            patch_size=patch_size,
        )

    def _patch_grid_from_slices(self, image, patch_slices, patch_size):
        assert image.ndim == 5, "DeepMI registration images must be (b,c,h,w,d)"
        assert image.shape[0] == 1, "DeepMI local aggregation expects one image pair"
        return torch.cat(
            [self._crop_pad_patch(image, slices, patch_size) for slices in patch_slices],
            dim=0,
        )

    def _fixed_image_hash(self, tensor):
        return hash(
            (
                tensor.untyped_storage().data_ptr(),
                tensor.storage_offset(),
                tuple(int(v) for v in tensor.shape),
                tuple(int(v) for v in tensor.stride()),
                tensor.dtype,
                tensor.device,
                tensor._version,
            )
        )

    def _patch_grid_slices(self, spatial_shape, patch_size):
        include_edge_patches = (
            self.cfg.eval.registration.metric.aggr_local.include_edge_patches
        )
        if include_edge_patches:
            return dense_patch_slices(
                image_size=spatial_shape,
                patch_size=patch_size,
                scan_interval=patch_size,
            )
        return list(
            iter_patch_slices(
                image_size=spatial_shape,
                patch_size=patch_size,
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
