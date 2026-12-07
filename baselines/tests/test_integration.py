import gc
from types import SimpleNamespace, MethodType
import torch
import pytest
from baselines.config import preset
from baselines.memory import Memory
from baselines.integration import attached
from baselines.kernels import sdpa
from .helpers import extract, freqs, batch


@pytest.mark.parametrize("heads,dim", [(2,12), (6,128), (10,128)])
@pytest.mark.parametrize('chunk_frames', [3, 4])
def test_real_native_attention_full_and_disabled_equivalence(heads,dim,chunk_frames):
    from baselines.cpu_native import attention_module
    model_fast = attention_module()
    # Both paths execute the unmodified native class AST with explicit CPU SDPA.
    with torch.random.fork_rng():
        torch.manual_seed(12)
        layer = model_fast.CausalWanSelfAttention(heads*dim, heads).eval()
    shape = (1, 120, heads, dim)
    cache = dict(k=torch.zeros(shape), v=torch.zeros(shape), global_end_index=torch.tensor(0), local_end_index=torch.tensor(0))
    memory = Memory(preset('full'), heads, freqs=freqs(dim=dim), chunk_frames=chunk_frames)
    hooked = dict(memory=memory)
    weights = {k: v.clone() for k, v in layer.state_dict().items()}
    with torch.no_grad():
        for chunk in range(5):
            for clean in (False, False, True):
                x = batch(chunk+int(clean),heads=heads,dim=dim,cf=chunk_frames)[0].flatten(2)
                cache['clean'] = hooked['clean'] = clean
                args = dict(seq_lens=torch.tensor([4*chunk_frames]), grid_sizes=torch.tensor([[chunk_frames,2,2]]),
                            freqs=freqs(dim=dim), current_start=chunk*4*chunk_frames, frame_seqlen=4)
                control = layer(x, kv_cache=cache, **args)
                actual = layer(x, kv_cache=hooked, **args)
                torch.testing.assert_close(control, actual, rtol=0, atol=0)
                if clean:
                    memory.finalize_clean()
    for k, v in layer.state_dict().items():
        torch.testing.assert_close(v, weights[k], rtol=0, atol=0)


def test_scoped_factory_rejects_conflicts_restores_and_does_not_retain_cache():
    model = SimpleNamespace(blocks=[None, None], freqs=freqs())
    pipeline = SimpleNamespace(infer_mode='causal_fast', model=model, sp_size=1, device=torch.device('cpu'))
    with pytest.raises(RuntimeError, match='intentional'):
        with attached(pipeline, preset('full'), attention_backend=sdpa) as f:
            assert pipeline.kv_memory_options['factory'] is f
            m = f('oldest', 2, layer=0)
            with pytest.raises(RuntimeError, match='reused'):
                f('oldest', 2, layer=0)
            del m
            gc.collect()
            assert len(f.memories) == 0
            raise RuntimeError('intentional')
    assert not hasattr(pipeline, 'kv_memory_options')
    assert not hasattr(pipeline, 'self_kv_cache')
    pipeline.kv_memory_options = {'mode': 'plrm'}
    with pytest.raises(ValueError, match='already attached'):
        with attached(pipeline, preset('full'), attention_backend=sdpa):
            pass
    assert pipeline.kv_memory_options == {'mode': 'plrm'}


@pytest.mark.parametrize('bank_frames', [12, 120])
@pytest.mark.parametrize('chunk_frames', [3, 4])
def test_relax_end_to_end_official_forward_beyond_eviction(bank_frames, chunk_frames):
    rope = extract('Relax-Forcing', 'wan/modules/causal_model.py', ['causal_rope_apply'])
    code = extract('Relax-Forcing', 'wan/modules/causal_model.py',
                   ['forward', '_score_candidates_second_half_relaxed'], cls='CausalWanSelfAttention',
                   extra=dict(causal_rope_apply=rope.causal_rope_apply, attention=sdpa))
    ident = torch.nn.Identity()
    obj = SimpleNamespace(num_heads=2, head_dim=12, profiling=False, norm_q=ident, norm_k=ident,
                          q=ident, k=ident, v=ident, o=ident, sink_frames=2, hist_frames=1,
                          tail_frames=1, local_attn_size=bank_frames, hist_position_idx=-2,
                          num_hist_candidates=4, lambda_redundancy=2., contiguous_rope=False)
    obj._score_candidates_second_half_relaxed = MethodType(code._score_candidates_second_half_relaxed, obj)
    cache = dict(k=torch.zeros(1,bank_frames*4,2,12), v=torch.zeros(1,bank_frames*4,2,12),
                 global_end_index=torch.tensor(0), local_end_index=torch.tensor(0))
    m = Memory(preset('relax', bank_frames=bank_frames), 2, freqs=freqs(), chunk_frames=chunk_frames)
    grid = torch.tensor([[chunk_frames,2,2]])
    for i in range(45):
        cache.pop('selected_hist_frame_idx', None)
        for clean in (False, False, True):
            x = batch(100+i+int(clean), cf=chunk_frames)[0]
            rotated = rope.causal_rope_apply(x, grid, freqs(), start_frame=chunk_frames*i)
            expected = code.forward(obj, x.flatten(2), torch.tensor([4*chunk_frames]), grid, freqs(), None,
                                    kv_cache=cache, current_start=4*chunk_frames*i)
            actual = m.forward(rotated, x, rotated, x, 4*chunk_frames*i, 4, clean=clean).flatten(2)
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=2e-6)
            if clean:
                m.finalize_clean()


def test_camera_alignment_matches_native_interpolation(tmp_path):
    import numpy as np
    from baselines.integration import camera_chunk_poses
    from baselines.cpu_native import camera_interpolator
    interpolate_camera_poses = camera_interpolator()
    poses = np.tile(np.eye(4), (41,1,1))
    poses[:, 0, 3] = np.arange(41)**2
    np.save(tmp_path/'poses.npy', poses)
    got = camera_chunk_poses(tmp_path, 41, 3)
    reference = interpolate_camera_poses(np.linspace(0,40,41), poses[:,:3,:3], poses[:,:3,3],
                                        np.linspace(0,40,9)).reshape(3,3,4,4).mean(1)
    torch.testing.assert_close(got, reference, rtol=0, atol=0)
    assert not torch.equal(got[:,0,3], torch.from_numpy(poses[::4][:9].reshape(3,3,4,4).mean(1)[:,0,3]).float())
