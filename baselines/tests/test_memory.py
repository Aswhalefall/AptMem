from dataclasses import replace
import copy
import pytest
import torch
from baselines.config import preset, Config, METHODS
from baselines.memory import Memory, SelectionCoordinator
from baselines.kernels import sdpa
from baselines.metrics import storage_bytes
from .helpers import batch, freqs


def small(method, **kw):
    opts = dict(window_frames=9, sink_frames=2, pc_budget_frames=7,
                pc_recent_frames=4, bank_frames=12, retrieval_frames=3)
    if method == 'relax':
        opts['recent_frames'] = 1
    opts.update(kw)
    return preset(method, **opts)


def make(method, **kwargs):
    poses = torch.eye(4).repeat(50, 1, 1)
    poses[:, 0, 3] = torch.arange(50).remainder(7)
    return Memory(small(method, **kwargs), 2, freqs=freqs(), poses=poses)


@pytest.mark.parametrize('method', METHODS)
def test_transaction_repeated_noisy_clean_immutable(method):
    m = make(method)
    for chunk in range(9):
        x = batch(chunk)
        old_total = m.total
        history = None if m.history is None else m.history.k.clone()
        for _ in range(3):
            y = m.forward(*x, chunk*12, 4)
            assert torch.isfinite(y).all()
            assert m.total == old_total
            if history is not None:
                torch.testing.assert_close(history, m.history.k, rtol=0, atol=0)
        yclean = m.forward(*x, chunk*12, 4, clean=True)
        torch.testing.assert_close(y, yclean, atol=0, rtol=0)
        assert m.total == old_total
        m.finalize_clean()
        assert m.total == old_total+12
        assert m.history.ids.unique().numel() == m.history.ids.numel()
        if method in ('fifo', 'attention_sink', 'deep_sink', 'deep_forcing'):
            assert m.history.ids.numel() <= 36
        if method == 'relax':
            assert m.history.ids.numel() <= 48
        # Clean inputs must not alias mutable cache storage.
        before = m.history.k.clone()
        x[2].zero_()
        torch.testing.assert_close(m.history.k, before, rtol=0, atol=0)
    assert m.metrics.commits == 9
    with pytest.raises(RuntimeError, match='no staged'):
        m.finalize_clean()


def test_full_dense_reference_and_rng():
    m = make('full')
    k, v = [], []
    for i in range(5):
        x = batch(i)
        k.append(x[2]); v.append(x[3])
        rng = torch.get_rng_state().clone()
        y = m.forward(*x, 12*i, 4, clean=True)
        ref = sdpa(x[0], torch.cat(k, 1), torch.cat(v, 1))
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        m.finalize_clean()
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


@pytest.mark.parametrize('method', ['fifo', 'attention_sink'])
def test_window_against_independent_dense_slice(method):
    m = make(method)
    keys, values = [], []
    for i in range(12):
        x = batch(i)
        keys.append(x[2]); values.append(x[3])
        allk, allv = torch.cat(keys, 1), torch.cat(values, 1)
        n = allk.shape[1]
        sink = 0 if method == 'fifo' else 8
        indices = sorted(set(range(min(n, sink))) | set(range(max(0, n-(36-sink)), n)))
        expected = sdpa(x[0], allk[:, indices], allv[:, indices])
        actual = m.forward(*x, i*12, 4, clean=True)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        m.finalize_clean()


def test_world_unique_history_noisy_bank_no_leak():
    events = []
    m = make('worldkv', trace_indices=True)
    m.metrics.callback = events.append
    for i in range(12):
        x = batch(i)
        m.forward(*x, i*12, 4)
        assert len(m.bank) == i
        m.forward(*x, i*12, 4, clean=True)
        read = events[-1]['read_token_ids']
        assert len(read) == len(set(read))
        assert all(j < (i+1)*12 for j in read)
        assert set(range(i*12, (i+1)*12)) <= set(read)
        m.finalize_clean()
        # 3 frames x 4 tokens, anchor full + half of remaining = 8, NOT 6.
        assert m.bank[-1].ids.numel() == 8
    assert any(e.get('retrieved_chunks') for e in events)
    assert m.owned_bytes()['cuda'] == 0


def test_relax_shared_selection_layer_order_and_reset():
    coord = SelectionCoordinator()
    m0, m1 = make('relax'), make('relax')
    m0.coordinator = m1.coordinator = coord
    m1.layer = 1
    for i in range(8):
        for m in (m0, m1):
            m.forward(*batch(i+m.layer), i*12, 4, clean=True)
        if m0._indices is not None:
            torch.testing.assert_close(m0._indices, m1._indices)
        m0.finalize_clean(); m1.finalize_clean()
    with pytest.raises(RuntimeError, match='layer 0'):
        m1.forward(*batch(33), 8*12, 4)


def test_deep_selection_once_current_kept_and_abort():
    m = make('deep_forcing')
    for i in range(3):
        m.forward(*batch(i), i*12, 4, clean=True); m.finalize_clean()
    x = batch(23)
    m.forward(*x, 36, 4)
    chosen = m._indices.clone()
    m.forward(*batch(999), 36, 4)
    torch.testing.assert_close(m._indices, chosen)
    assert set(range(36, 48)) <= set(chosen.tolist())
    before = m.history.k.clone()
    qbefore = m.win_q.clone()
    m.abort_chunk()
    torch.testing.assert_close(m.history.k, before)
    torch.testing.assert_close(m.win_q, qbefore)
    m.forward(*x, 36, 4)
    torch.testing.assert_close(m._indices, chosen)
    m.forward(*x, 36, 4, clean=True); m.finalize_clean()
    assert m.history.ids.numel() == 7*4


def test_invalid_inputs_and_staging():
    m = make('full')
    x = batch()
    with pytest.raises(ValueError, match='noncontiguous'):
        m.forward(*x, 12, 4)
    with pytest.raises(ValueError, match='complete'):
        m.forward(*x, 0, 3)
    m.forward(*x, 0, 4, clean=True)
    with pytest.raises(RuntimeError, match='finalize'):
        m.forward(*x, 0, 4)
    m.abort_chunk()
    m.forward(*x, 0, 4, clean=True); m.finalize_clean()
    with pytest.raises(ValueError, match='noncontiguous'):
        m.forward(*x, 0, 4)
    with pytest.raises(ValueError, match='WorldKV needs'):
        Memory(preset('worldkv'), 2)
    with pytest.raises(ValueError, match='PC recent'):
        Memory(preset('deep_forcing', pc_recent_frames=2), 2)


def test_physical_storage_counts_views_once():
    x = torch.ones(100)
    assert storage_bytes([x[:1], x[1:2]]) == {'cpu': 400, 'cuda': 0}


def test_profile_flops_and_logger_fields():
    m = make('full', profile=True)
    events = []
    m.metrics.callback = events.append
    m.forward(*batch(), 0, 4, clean=True); m.finalize_clean()
    row = events[0]
    assert row['qk_av_flops'] == 4*1*2*12*12*12
    assert row['selection_flops'] is None
    assert row['timings_s']['attention'] > 0
    assert events[1]['timings_s']['commit'] > 0


def test_world_read_matches_dense_gather_of_original_clean_tokens():
    m = make('worldkv', trace_indices=True)
    events, keys, values = [], [], []
    m.metrics.callback = events.append
    for i in range(12):
        tensors = batch(i+100)
        keys.append(tensors[2]); values.append(tensors[3])
        actual = m.forward(*tensors,i*12,4,clean=True)
        ids = events[-1]['read_token_ids']
        expected = sdpa(tensors[0],torch.cat(keys,1)[:,ids],torch.cat(values,1)[:,ids])
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        m.finalize_clean()


def test_deep_top_role_persists_between_evictions():
    cfg = small('deep_forcing', window_frames=12)
    memory = Memory(cfg,2,freqs=freqs())
    all_keys = []
    observed = []
    def reader(q,k,v):
        observed.append(k.clone())
        return sdpa(q,k,v)
    memory.attention = reader
    saw_uncompressed_after_compression = False
    for i in range(9):
        tensors = batch(i+400)
        all_keys.append(tensors[2])
        had_top = memory.pc_top_tokens > 0
        memory.forward(*tensors,i*12,4,clean=True)
        if had_top and memory._indices is None:
            saw_uncompressed_after_compression = True
        current_ids = torch.arange(i*12,(i+1)*12)
        ids = current_ids if memory.history is None else torch.cat((memory.history.ids,current_ids))
        if memory._indices is not None:
            ids = ids[memory._indices]
        if i >= 4:
            top = (cfg.pc_budget_frames-cfg.sink_frames-cfg.pc_recent_frames)*4
            tail_start = cfg.sink_frames*4+top
            dst = ids//4
            dst[:tail_start] = dst[tail_start] - tail_start//4 + torch.arange(tail_start)//4
            source = torch.cat(all_keys,1)[:,ids]
            expected = source.clone()
            # Independent real-valued 2D rotations, not temporal_rebase.
            delta = dst-ids//4
            angles = torch.angle(freqs()[delta.abs(),:2]) * delta.sign()[:,None]
            real,imag = source[...,:4:2].double(),source[...,1:4:2].double()
            cos,sin = angles.cos()[None,:,None],angles.sin()[None,:,None]
            expected[...,:4:2] = (real*cos-imag*sin).float()
            expected[...,1:4:2] = (real*sin+imag*cos).float()
            torch.testing.assert_close(observed[-1],expected,rtol=1e-6,atol=1e-6)
        memory.finalize_clean()
    assert saw_uncompressed_after_compression
