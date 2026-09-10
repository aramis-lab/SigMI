"""cuda local histograms with MONAI-compatible per-window intensity ranges."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from eval.registration.mapping_utils import sample_image_pair_and_masks


@lru_cache(maxsize=1)
def histogram_extension():
    """compile once per process; torch reuses the on-disk build between runs."""
    source = Path(__file__).with_name("cuda") / "local_histogram.cu"
    flags = ["-O3", "--fmad=false"]
    identity = source.read_bytes() + torch.__version__.encode() + repr(flags).encode()
    name = f"sigmi_local_histogram_{sha256(identity).hexdigest()[:16]}"
    build_directory = Path(__file__).resolve().parents[2] / "build" / "sigmi_torch_extensions" / name
    build_directory.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(source)],
        build_directory=str(build_directory),
        extra_cuda_cflags=flags,
        verbose=False,
    )


def cuda_histogram_costs(metric, first, second, first_mask, second_mask, offsets, spacing, local=True):
    """score offsets directly on control-cell unions without expanded bin fields."""
    first, second = first.float().contiguous(), second.float().contiguous()
    first_mask, second_mask = first_mask.contiguous(), second_mask.contiguous()
    assert first.is_cuda
    assert not first.requires_grad and not second.requires_grad, "cost volumes are forward-only"
    if local:
        ranges = first.new_zeros((first.shape[1], 4))
    else:
        a, b = first[0, :, first_mask[0, 0]], second[0, :, second_mask[0, 0]]
        ranges = torch.stack((a.amin(1), a.amax(1), b.amin(1), b.amax(1)), 1).contiguous()
    nmi = metric.name == "nmi"
    return histogram_extension().costs(
        first, second, first_mask, second_mask,
        offsets.to(device=first.device, dtype=torch.int64).contiguous(), ranges,
        spacing, metric.cost_patch_size, metric.upstream.num_bins, local, nmi,
        metric.upstream.smooth_nr, metric.upstream.smooth_dr,
        metric.entropy_epsilon if nmi else 1e-7,
    )


def cuda_histogram_cost_volume(metric, direction_index, fixed, moving, displacement_mesh, sampling_spacing):
    """score all candidates with independently ranged local histograms."""
    first, second, fm, mm, _ = sample_image_pair_and_masks(fixed, moving, metric.channel_mode)
    rounded = displacement_mesh.round()
    assert torch.allclose(displacement_mesh, rounded, rtol=0, atol=1e-5)
    offsets = -rounded.reshape(3, -1).T * sampling_spacing
    return cuda_histogram_costs(metric, first, second, fm, mm, offsets, sampling_spacing)


def cuda_histogram_local_costs(metric, direction_index, fixed, moving, displacement, sampling_spacing):
    """use the same local-bin definition for single-candidate callers."""
    first, second, fm, mm, _ = sample_image_pair_and_masks(fixed, moving, metric.channel_mode)
    offsets = torch.tensor([displacement], device=first.device, dtype=torch.int64)
    return cuda_histogram_costs(metric, first, second, fm, mm, offsets, sampling_spacing)[0]
