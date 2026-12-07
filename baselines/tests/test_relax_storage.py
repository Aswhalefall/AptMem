"""Regression for full-bank concatenation OOM; candidate/selection budgets unchanged."""
import torch
from baselines.config import preset
from baselines.memory import Memory
from baselines.metrics import storage_bytes
from baselines.relax_storage import FrameBank
from .helpers import batch, freqs


def test_default_bank_keeps_candidates_but_never_concatenates_whole_kv(monkeypatch):
    memory = Memory(preset('relax'), 2, freqs=freqs())
    cat_lengths = []
    original_cat = torch.cat

    def bounded_cat(tensors, dim=0, **kwargs):
        tensors = tuple(tensors)
        if tensors and dim == 1 and tensors[0].ndim == 4 and tensors[0].shape[2:] == (2,12):
            cat_lengths.append(sum(t.shape[1] for t in tensors))
        return original_cat(tensors, dim=dim, **kwargs)

    def no_dense_bank(_):
        raise AssertionError('rollout materialized whole candidate K/V bank')

    monkeypatch.setattr(torch, 'cat', bounded_cat)
    monkeypatch.setattr(FrameBank, 'k', property(no_dense_bank))
    monkeypatch.setattr(FrameBank, 'v', property(no_dense_bank))
    for i in range(45):
        tensors = batch(700+i)
        memory.forward(*tensors, i*12, 4)
        memory.forward(*tensors, i*12, 4, clean=True)
        memory.finalize_clean()
        assert len(memory.history.frames) == min((i+1)*3,120)
        # Boundary compaction releases expired portions' backing storage.
        bank = memory.history
        physical = storage_bytes([t for f in bank.frames for t in (f.k,f.v)])['cpu']
        assert physical == bank.num_tokens*2*12*4*2
    assert max(cat_lengths) <= 7*4  # 2 Sink + 1 History + 1 Tail + 3 Current
