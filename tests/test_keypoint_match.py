import numpy as np
import torch

from eval.keypoint_match.core import ranked_topk, oracle_topk, matching_scores, sample_features, summarize, voxel_to_world, world_to_voxel


def test_world_geometry_with_oblique_nonisotropic_affine():
    affine = np.array([[0, -2, 0, 19], [3, 0, 0, -8], [0, 0, 4, 7], [0, 0, 0, 1.]])
    voxels = np.array([[1., 2, 3], [2, 2, 3]])
    world = voxel_to_world(voxels, affine)
    np.testing.assert_allclose(world_to_voxel(world, affine), voxels)
    np.testing.assert_allclose(np.linalg.norm(world[1] - world[0]), 3)


def test_noncubic_xyz_sampling_and_subvoxel_interpolation():
    x, y, z = torch.meshgrid(torch.arange(4.), torch.arange(5.), torch.arange(6.), indexing='ij')
    features = (x + 10*y + 100*z)[None, None]
    query = torch.tensor([[1.5, 2.5, 3.5]])
    torch.testing.assert_close(sample_features(features, query), torch.tensor([[376.5]]))


def test_l2_preserves_magnitudes_instead_of_cosine_matching():
    query = torch.tensor([[1., 0.]])
    candidates = torch.tensor([[100., 0.], [1., 1.]])
    for method in ['mind_ssc', 'anatomix']:
        scores = matching_scores(query, candidates, method, None)
        assert scores.argmax().item() == 1
        torch.testing.assert_close(scores, torch.tensor([[-99., -1.]]))


def test_inclusive_sdr_thresholds_and_mm_aggregation():
    result = summarize([0, 3, 6, 7], [3, 6])
    assert result['sdr_le_3_mm_percent'] == 50
    assert result['sdr_le_6_mm_percent'] == 75
    assert result['tre_mean_mm'] == 4


def test_ranked_topk_chunk_ties_and_oracle_metrics():
    scores = torch.tensor([[1., 4., 4., 2., 4.]])
    indices = torch.tensor([[4, 3, 1, 0, 2]])
    values, ids = ranked_topk(scores, indices, 4)
    assert ids.tolist() == [[1, 2, 3, 0]]
    a, b = ranked_topk(scores[:, :2], indices[:, :2], 4)
    c, d = ranked_topk(scores[:, 2:], indices[:, 2:], 4)
    av, ai = ranked_topk(torch.cat((a,c),1), torch.cat((b,d),1),4)
    torch.testing.assert_close(values,av); torch.testing.assert_close(ids,ai)
    result = oracle_topk(np.array([[9., 6., 3.], [7., 2., 1.]]), [1,2,3], [3,6])
    assert result['1']['tre_mean_mm'] == 8
    assert result['2']['sdr_le_6_mm_percent'] == 100
    assert result['3']['tre_mean_mm'] == 2
