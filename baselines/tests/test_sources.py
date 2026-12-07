import math
from types import SimpleNamespace
import pytest
import torch
from baselines.kernels import (HeadCollective, world_compress_indices, relax_select,
                              participative_scores, sink_top_recent, temporal_rebase, pose_retrieve)
from .helpers import extract, freqs, batch


@pytest.mark.parametrize('pooled', [False, True])
@pytest.mark.parametrize('ratio', [.25, .5, 1.])
def test_worldkv_official_compression(pooled, ratio):
    upstream = extract('WorldKV', 'wan/modules/model_fast.py', ['_compress_retrieval_kv'])
    _, _, k, v = batch(ft=7)
    idx = world_compress_indices(k, 3, 7, ratio, pooled, HeadCollective())
    a, b = upstream._compress_retrieval_kv(k, v, 3, 7, ratio, False, pooled=pooled)
    torch.testing.assert_close(k[:, idx], a, rtol=0, atol=0)
    torch.testing.assert_close(v[:, idx], b, rtol=0, atol=0)
    assert idx.unique().numel() == idx.numel()


@pytest.mark.parametrize('middle', [1, 2, 3, 4, 9, 20])
def test_relax_official_selector(middle):
    upstream = extract('Relax-Forcing', 'wan/modules/causal_model.py',
                       ['_score_candidates_second_half_relaxed'], cls='CausalWanSelfAttention')
    _, k, _, _ = batch(cf=middle+3)
    obj = SimpleNamespace(num_hist_candidates=4, hist_frames=1)
    expected = upstream._score_candidates_second_half_relaxed(obj, {'k': k}, 8, middle, 4, 8, 4, k.shape[1], 2.)
    if expected is None:
        expected = torch.arange(middle)
    got = relax_select(k, 4, 2, 1, 1, 4, 2., HeadCollective())
    torch.testing.assert_close(got, expected+2)


def test_deep_official_scores_and_keep():
    upstream = extract('DeepForcing', 'wan/modules/causal_model.py', ['_mkv_select_indices'])
    q, _, k, _ = batch(cf=8)
    q = q[:, -8:]
    score = participative_scores(q, k, HeadCollective())
    expected = torch.bmm(q.flatten(2).sum(1, keepdim=True), k.flatten(2).transpose(1, 2)).squeeze(1)/(math.sqrt(12)*2)
    torch.testing.assert_close(score, expected)
    selected = sink_top_recent(score, 32, 8, 8, 24)
    keep, _, _ = upstream._mkv_select_indices(expected, 32, 8, 8, 8, k.device)
    torch.testing.assert_close(selected, keep[0])


@pytest.mark.parametrize('delta', [-31, 0, 29])
def test_rope_vs_official_time_shift(delta):
    upstream = extract('WorldKV', 'wan/modules/model_fast.py', ['_rope_time_delta_mul_'])
    _, _, k, _ = batch()
    before = k.clone()
    expected = k.clone()
    upstream._rope_time_delta_mul_(expected, freqs(), delta)
    src = torch.full((12,), 32, dtype=torch.long)
    actual = temporal_rebase(k, src, src+delta, freqs())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(k, before, rtol=0, atol=0)
    torch.testing.assert_close(actual[..., 4:], k[..., 4:], rtol=0, atol=0)


def test_rope_against_fresh_3d_rotation():
    upstream = extract('WorldKV', 'wan/modules/model_fast.py', ['causal_rope_apply'])
    _, pre, _, _ = batch()
    grid = torch.tensor([[3, 2, 2]])
    source = upstream.causal_rope_apply(pre, grid, freqs(), start_frame=7)
    target = upstream.causal_rope_apply(pre, grid, freqs(), start_frame=19)
    ids = torch.arange(12)//4
    actual = temporal_rebase(source, ids+7, ids+19, freqs())
    torch.testing.assert_close(actual, target, rtol=1e-5, atol=5e-7)
    with pytest.raises(ValueError, match='outside'):
        temporal_rebase(source, ids, ids+1000, freqs())


def test_pose_retrieval_squared_translation_and_rotation():
    poses = torch.eye(4).repeat(5, 1, 1)
    poses[:, 0, 3] = torch.tensor([5., 2., 1., -2., 0.])
    assert pose_retrieve(poses, [0, 1, 2, 3], 4, 1) == [2]
    poses[2, :3, :3] = torch.diag(torch.tensor([-1., -1., 1.]))
    # A nearby, reversed camera loses to translation distance 2 with aligned rotation.
    assert pose_retrieve(poses, [0, 1, 2], 4, 1) == [1]
    assert pose_retrieve(poses, [], 4, 1) == []
