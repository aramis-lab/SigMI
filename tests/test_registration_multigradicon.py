from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from hydra import compose, initialize_config_dir
from icon_registration import config as icon_config
from icon_registration.itk_wrapper import register_pair, register_pair_with_mask
from icon_registration.network_wrappers import RegistrationModule
import itk
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from eval.registration.multigradicon_upstream import GradientICONSparse, preprocess
from eval.registration.solvers.factory import build_solver
import eval.registration.solvers.multigradicon as adapter


ROOT = Path(__file__).parents[1]
UPSTREAM = ROOT / "third_party/uniGradICON/src/unigradicon/__init__.py"
OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _config():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
        return compose(config_name="pipeline", overrides=[
            "run.name=multigradicon_test", "eval/registration=multigradicon",
            f"project_root={ROOT}",
        ]).eval.registration


def _sample():
    values = torch.rand((1, 1, 9, 11, 13), generator=torch.Generator().manual_seed(5))
    # Rotated, anisotropic RAS geometry exercises both spatial and vector axis conversion.
    affine = torch.tensor([[0., -1.7, 0., 3.], [1.2, 0., 0., -4.],
                           [0., 0., 2.1, 5.], [0., 0., 0., 1.]], dtype=torch.float64)
    moving_affine = affine.clone()
    moving_affine[:3, 3] += torch.tensor([0.3, -0.2, 0.4])
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[:, :, :2] = False
    return {"fixed": values, "moving": torch.roll(values, 1, 2),
            "fixed_mask": mask, "moving_mask": mask.clone(),
            "fixed_nifti_affine": affine, "moving_nifti_affine": moving_affine,
            "initial_affine": torch.eye(3, 4)}


class ShiftNetwork(RegistrationModule):
    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor([0.01, -0.02, 0.03]).reshape(1, 3, 1, 1, 1))

    def forward(self, image_A, image_B):
        shift = self.shift * 1
        return lambda coordinates: coordinates + shift


def _tiny_network(input_shape, include_last_step, lmbda, loss_fn, use_label,
                  apply_intensity_conservation_loss):
    network = GradientICONSparse(ShiftNetwork(), loss_fn, lmbda, use_label,
                                apply_intensity_conservation_loss)
    network.assign_identity_map(input_shape)
    return network


@pytest.fixture
def tiny_solver(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    cfg = _config()
    cfg.solver.input_shape = [1, 1, 12, 12, 12]
    cfg.solver.io_iterations = None
    cfg.solver.similarity.sigma = 1
    cfg.solver.checkpoint_path = str(tmp_path / "weights.trch")
    torch.save(ShiftNetwork().state_dict(), cfg.solver.checkpoint_path)
    monkeypatch.setattr(adapter, "make_network", _tiny_network)
    return cfg


def test_upstream_copy_is_byte_identical():
    if not UPSTREAM.exists():
        pytest.skip("source comparison requires the optional third_party clone")
    assert UPSTREAM.read_bytes() == (ROOT / "eval/registration/multigradicon_upstream/__init__.py").read_bytes()


@pytest.mark.parametrize("modality", ["ct", "mri"])
def test_preprocessing_matches_cloned_upstream(modality):
    if not UPSTREAM.exists():
        pytest.skip("source comparison requires the optional third_party clone")
    spec = spec_from_file_location("multigradicon_reference", UPSTREAM)
    reference = module_from_spec(spec)
    spec.loader.exec_module(reference)
    sample = _sample()
    image = adapter._itk_image(sample["fixed"] * 3000 - 1200, sample["fixed_nifti_affine"])
    np.testing.assert_array_equal(np.array(adapter._preprocess(image, modality, .99)),
                                  np.array(reference.preprocess(image, modality)))


def test_sparse_ultrasound_normalization_preserves_padding_and_geometry():
    values = np.zeros((20, 30, 40), dtype=np.float32)
    values[0, 0, :4] = [10, 20, 30, 100]
    image = itk.image_from_array(values)
    image.SetSpacing((1.2, 2.3, 3.4))
    image.SetOrigin((4., 5., 6.))
    assert np.quantile(values, .99) == 0
    normalized = adapter._preprocess(image, "us", .5)
    expected = np.clip(values / 25., 0, 1)
    np.testing.assert_allclose(itk.array_from_image(normalized), expected)
    assert tuple(normalized.GetSpacing()) == tuple(image.GetSpacing())
    assert tuple(normalized.GetOrigin()) == tuple(image.GetOrigin())
    np.testing.assert_array_equal(normalized.GetDirection(), image.GetDirection())


def test_itk_boundary_preserves_xyz_and_physical_geometry():
    sample = _sample()
    image = adapter._itk_image(sample["fixed"], sample["fixed_nifti_affine"])
    np.testing.assert_array_equal(np.array(image).transpose(2, 1, 0), sample["fixed"][0, 0])
    xyz = torch.tensor([2., 3., 4., 1.], dtype=torch.float64)
    expected_ras = (sample["fixed_nifti_affine"] @ xyz)[:3]
    np.testing.assert_allclose(image.TransformIndexToPhysicalPoint((2, 3, 4)),
                               expected_ras.numpy() * [-1, -1, 1])
    transform = itk.TranslationTransform[itk.D, 3].New()
    transform.SetOffset((0.5, -0.7, 1.1))
    displacement = adapter._evaluator_displacement(
        transform, image, sample["fixed_nifti_affine"], sample["moving_nifti_affine"],
    )
    for index in [(0, 0, 0), (2, 3, 4), (8, 10, 12)]:
        physical_lps = image.TransformIndexToPhysicalPoint(index)
        warped_lps = np.array(transform.TransformPoint(physical_lps))
        warped_ras = torch.tensor([*(warped_lps * [-1, -1, 1]), 1.], dtype=torch.float64)
        moving_xyz = (torch.linalg.inv(sample["moving_nifti_affine"]) @ warped_ras)[:3]
        torch.testing.assert_close(displacement[:, *index], (moving_xyz - torch.tensor(index)).float(),
                                   rtol=0, atol=2e-6)
    assert displacement.shape == (3, 9, 11, 13)


def test_standalone_contract_and_config(tiny_solver):
    cfg = tiny_solver
    assert cfg.metric is None
    solver = build_solver(cfg, "cpu", None)
    assert solver.standalone
    with pytest.raises(AssertionError, match="does not accept"):
        solver.register(object(), None, None)
    cfg.metric = {"name": "mindssc"}
    with pytest.raises(AssertionError, match="requires eval.registration.metric=null"):
        build_solver(cfg, "cpu", None)
    with pytest.raises(AssertionError, match="requires metric=null"):
        adapter.MultiGradICONSolver(cfg, "cpu")


@pytest.mark.parametrize("io_steps", [None, 1])
@pytest.mark.parametrize("mask_mode", ["none", "intensity", "loss"])
def test_adapter_matches_upstream_pair_registration(tiny_solver, tmp_path, io_steps, mask_mode):
    cfg = tiny_solver
    cfg.solver.io_iterations = io_steps
    cfg.solver.io_learning_rate = 0.00013
    cfg.solver.use_masks = mask_mode != "none"
    cfg.solver.loss_function_masking = mask_mode == "loss"
    solver = build_solver(cfg, "cpu", None)
    initial_parameters = {name: value.clone() for name, value in solver.network.state_dict().items()}
    sample = _sample()
    fixed = adapter._itk_image(sample["fixed"], sample["fixed_nifti_affine"])
    moving = adapter._itk_image(sample["moving"], sample["moving_nifti_affine"])
    fixed_mask = adapter._itk_image(sample["fixed_mask"], sample["fixed_nifti_affine"]) if cfg.solver.use_masks else None
    moving_mask = adapter._itk_image(sample["moving_mask"], sample["moving_nifti_affine"]) if cfg.solver.use_masks else None
    torch.manual_seed(99)
    if mask_mode == "loss":
        transform, _, loss = register_pair_with_mask(
            solver.network, preprocess(moving, "mri"), preprocess(fixed, "mri"),
            mask_A=moving_mask, mask_B=fixed_mask,
            finetune_steps=io_steps, learning_rate=cfg.solver.io_learning_rate, return_artifacts=True,
        )
    else:
        transform, _, loss = register_pair(
            solver.network, preprocess(moving, "mri", moving_mask), preprocess(fixed, "mri", fixed_mask),
            finetune_steps=io_steps, learning_rate=cfg.solver.io_learning_rate, return_artifacts=True,
        )
    expected = itk.resample_image_filter(
        moving, transform=transform, interpolator=itk.LinearInterpolateImageFunction.New(moving),
        use_reference_image=True, reference_image=fixed,
    )
    expected_displacement = adapter._evaluator_displacement(
        transform, fixed, sample["fixed_nifti_affine"], sample["moving_nifti_affine"],
    )
    torch.manual_seed(99)
    result = solver.register(None, sample, tmp_path)
    np.testing.assert_array_equal(result["warped_moving"][0, 0], np.array(expected).transpose(2, 1, 0))
    torch.testing.assert_close(result["displacement"], expected_displacement, rtol=0, atol=0)
    assert result["history"][0]["loss"] == loss.all_loss
    assert len(result["debug_warped"]) == 1
    for name, value in solver.network.state_dict().items():
        torch.testing.assert_close(value, initial_parameters[name], rtol=0, atol=0)
    assert not hasattr(solver.network, "phi_AB")


@pytest.mark.parametrize("field,value", [("io_iterations", 0), ("io_learning_rate", 0),
                                         ("loss_function_masking", True), ("intensity_conservation_loss", True)])
def test_invalid_runtime_options_fail_before_loading_weights(field, value):
    cfg = _config()
    cfg.solver.use_masks = False
    cfg.solver[field] = value
    with pytest.raises(AssertionError):
        adapter.MultiGradICONSolver(cfg, "cpu")
