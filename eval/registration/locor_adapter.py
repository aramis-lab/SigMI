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
