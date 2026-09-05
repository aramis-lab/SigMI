"""compare wrappers with installed MONAI losses and the released SRWCR source."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from composable_mapping import mappable
from monai.losses import GlobalMutualInformationLoss, LocalNormalizedCrossCorrelationLoss
import numpy as np
from omegaconf import OmegaConf
from scipy.stats import entropy
import torch

from eval.metrics.factory import build_metric
from eval.registration.mapping_utils import axis_aligned_nifti_affine, tensor_to_mapping


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_HASHES = {
    "srwcr_upstream/local_least_squares_error.py":
        "6a4f0d4c9d26e932b7ceb65365915ed1aa8c7caac6fbb5706ae000084e89c7bd",
}


def load_source(name, path):
    """load the reference directly without installing its package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mapping(values, mask):
    return tensor_to_mapping(
        values, mask, axis_aligned_nifti_affine(torch.tensor([1.0, 1.5, 2.0]))
    )


def check(srwcr_source):
    """check byte identity, mapping loss, and moving-image gradient parity."""
    for relative, original in [
        ("srwcr_upstream/local_least_squares_error.py", srwcr_source),
    ]:
        vendored = Path(__file__).parent / relative
        assert hashlib.sha256(vendored.read_bytes()).hexdigest() == UPSTREAM_HASHES[relative]
        assert vendored.read_bytes() == original.read_bytes(), f"source differs: {relative}"
    srwcr = load_source("srwcr_reference", srwcr_source)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(420)
    fixed = torch.rand((1, 1, 8, 10, 12), generator=generator)
    moving = torch.rand(fixed.shape, generator=generator, requires_grad=True)
    mask = torch.ones_like(fixed, dtype=torch.bool)
    report = {}
    for name in ("local_ncc", "mattes_mi", "srwcr", "nmi"):
        cfg = OmegaConf.load(ROOT / "config/eval/metric" / f"{name}.yaml")
        metric = build_metric(cfg, model=None)
        actual = metric.loss(mapping(fixed, mask), mapping(moving, mask))
        gradient = torch.autograd.grad(actual, moving)[0]
        assert gradient.isfinite().all() and gradient.norm() > 0
        if name == "local_ncc":
            reference = LocalNormalizedCrossCorrelationLoss(
                kernel_size=cfg.kernel_size, kernel_type=cfg.kernel_type,
                smooth_nr=cfg.smooth_nr, smooth_dr=cfg.smooth_dr,
            )(moving, fixed)
        elif name == "mattes_mi":
            reference = GlobalMutualInformationLoss(
                kernel_type="b-spline", num_bins=cfg.num_bins,
                smooth_nr=cfg.smooth_nr, smooth_dr=cfg.smooth_dr,
            )(moving, fixed)
        elif name == "srwcr":
            reference = srwcr.local_least_squares_error(
                mappable(moving, mask=mask), mappable(fixed, mask=mask),
                stride=cfg.window_stride, n_bins=cfg.num_bins,
            ).mean()
        else:
            # Independent NumPy Gaussian histogram + SciPy entropy reduction.
            # This validates our NMI extension, not a claim of NiftyReg parity.
            centers = np.linspace(0, 1, cfg.num_bins)
            sigma = np.diff(centers).mean() * cfg.sigma_ratio
            a = np.exp(-0.5 * ((moving.detach().numpy().reshape(-1, 1) - centers) / sigma)**2)
            b = np.exp(-0.5 * ((fixed.numpy().reshape(-1, 1) - centers) / sigma)**2)
            a /= a.sum(axis=1, keepdims=True)
            b /= b.sum(axis=1, keepdims=True)
            joint = a.T @ b / a.shape[0]
            expected = -(entropy(joint.sum(axis=0)) + entropy(joint.sum(axis=1))) / entropy(joint.ravel())
            np.testing.assert_allclose(actual.item(), expected, atol=2e-6, rtol=2e-6)
            report[name] = {"loss": actual.item(), "reference": float(expected),
                            "gradient_norm": gradient.norm().item(),
                            "reference_kind": "independent Gaussian Parzen + SciPy entropy"}
            continue
        expected_gradient = torch.autograd.grad(reference, moving)[0]
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(gradient, expected_gradient, atol=1e-6, rtol=1e-5)
        report[name] = {"loss": actual.item(), "reference": reference.item(),
                        "loss_absolute_error": (actual - reference).abs().item(),
                        "gradient_max_absolute_error": (gradient - expected_gradient).abs().max().item()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--srwcr-source", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.srwcr_source), indent=2))


if __name__ == "__main__":
    main()
