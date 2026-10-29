import numpy as np
import torch
import torch.nn.functional as F

from eval.keypoint_match.core import sample_features, matching_scores
from eval.metrics.utils import minmax_normalize_values


def audit_features(image, dense, xyz, model, device):
    """check real rf33 patch parity and quantify fractional-query interpolation differences."""
    image=minmax_normalize_values(image)
    radius=model.receptive_field//2
    padded=F.pad(image,(radius,)*6)
    rounded=np.rint(xyz).astype(int)
    patches=torch.cat([padded[:,:,p[0]:p[0]+2*radius+1,p[1]:p[1]+2*radius+1,p[2]:p[2]+2*radius+1] for p in rounded])
    direct=model.encode(patches.to(device),stride=1,pad=False).flatten(1).cpu()
    integer=sample_features(dense,torch.tensor(rounded,dtype=torch.float32))
    torch.testing.assert_close(direct,integer,rtol=2e-4,atol=2e-5)
    offsets=torch.stack(torch.meshgrid(*[torch.arange(-radius,radius+1,dtype=torch.float32)]*3,indexing='ij'),dim=-1)
    coordinates=torch.tensor(xyz,dtype=torch.float32)[:,None,None,None]+offsets[None]
    shape=torch.tensor(image.shape[2:],dtype=torch.float32)
    grid=(2*coordinates/(shape-1)-1).flip(-1)
    floating_patches=F.grid_sample(image.expand(len(xyz),-1,-1,-1,-1),grid,align_corners=True)
    floating=model.encode(floating_patches.to(device),stride=1,pad=False).flatten(1).cpu()
    interpolated=sample_features(dense,torch.tensor(xyz,dtype=torch.float32))
    cosine=F.cosine_similarity(floating,interpolated)
    scores=matching_scores(interpolated.to(device),direct.to(device),'sigmi',model)
    unit_query=F.normalize(interpolated.to(device),dim=1);unit_target=F.normalize(direct.to(device),dim=1)
    shift=model.pmi(model.siglip_bias);temperature=model.siglip_temp
    assert float(temperature)>0
    expected=temperature*(unit_query@unit_target.T)+shift
    torch.testing.assert_close(scores,expected,rtol=2e-4,atol=2e-5)
    return dict(integer_tiled_direct_parity=True,max_absolute_integer_error=float((direct-integer).abs().max()),fractional_interpolated_vs_resampled_patch_cosine=cosine.tolist(),pmi_equals_positive_temperature_cosine_plus_constant=True,temperature=float(temperature),shift=float(shift),note='fractional features and features of fractionally resampled patches are different operations; comparison is diagnostic only, no prediction change')
