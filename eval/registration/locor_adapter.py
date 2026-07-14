import torch


def project_tensor_to_locor_values(tensor):
    """convert project image tensors to locor's internal axis order.

    project tensors are shaped (b,c,z,y,x); locor volumes use (b,c,x,y,z).
    normalized point coordinates stay xyz on both sides.
    """
    assert tensor.ndim == 5, "project registration tensors must be (b,c,z,y,x)"
    return tensor.detach().cpu().float().permute(0, 1, 4, 3, 2).contiguous()


def locor_values_to_project_tensor(values):
    """convert locor image values back to project tensor axis order."""
    assert values.ndim == 5, "LoCoR values must be (b,c,x,y,z)"
    return values.detach().cpu().permute(0, 1, 4, 3, 2).contiguous().float()


def landmarks_from_locor_displacement(reference_landmarks, displacement):
    """apply a locor voxel displacement field to normalized xyz landmarks."""
    disp = displacement[0].detach().cpu()
    assert disp.ndim == 4 and disp.shape[0] == 3, "LoCoR displacement must be (3,x,y,z)"
    spatial_xyz = torch.tensor(disp.shape[1:], dtype=torch.float32)
    half_fov_xyz = (spatial_xyz - 1.0) / 2.0
    points = reference_landmarks.detach().cpu().float()
    indices = ((points + 1.0) * 0.5 * (spatial_xyz - 1.0)).round().long()
    indices = indices.clamp_min(0)
    indices[:, 0] = indices[:, 0].clamp_max(disp.shape[1] - 1)
    indices[:, 1] = indices[:, 1].clamp_max(disp.shape[2] - 1)
    indices[:, 2] = indices[:, 2].clamp_max(disp.shape[3] - 1)
    sampled_disp = disp[:, indices[:, 0], indices[:, 1], indices[:, 2]].t()
    return points + sampled_disp / half_fov_xyz
