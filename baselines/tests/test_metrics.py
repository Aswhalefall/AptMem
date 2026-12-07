import pytest
import torch
from baselines.metrics import JSONL
from baselines.profiling import ForwardTrace
from baselines.memory import Memory
from baselines.config import preset
from .helpers import batch, freqs


def test_forward_hooks_removed_on_success_and_failure():
    model = torch.nn.Linear(4,4)
    rng = torch.get_rng_state().clone()
    weights = {k:v.clone() for k,v in model.state_dict().items()}
    with ForwardTrace(model, 'cpu') as trace:
        model(torch.ones(1,4))
    rows = trace.resolve()
    assert len(rows) == 1 and rows[0]['cuda_forward_ms'] is None
    assert rows[0]['host_forward_s'] >= 0
    assert not model._forward_hooks and not model._forward_pre_hooks
    with pytest.raises(RuntimeError):
        with ForwardTrace(model, 'cpu'):
            model(torch.ones(1,5))
    assert not model._forward_hooks and not model._forward_pre_hooks
    torch.testing.assert_close(torch.get_rng_state(), rng)
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v,weights[k])


def test_log_does_not_overwrite(tmp_path):
    path = tmp_path/'events.jsonl'
    logger = JSONL(path)
    logger({'event':'test'})
    logger.close()
    with pytest.raises(FileExistsError):
        JSONL(path)
    assert path.read_text() == '{"event": "test"}\n'


def test_world_retrieval_reused_within_chunk():
    poses = torch.eye(4).repeat(12,1,1)
    poses[:,0,3] = torch.arange(12).float()
    memory = Memory(preset('worldkv'), 2, freqs=freqs(), poses=poses)
    for i in range(5):
        memory.forward(*batch(i), i*12, 4, clean=True); memory.finalize_clean()
    memory.forward(*batch(77),60,4)
    retrieved = memory._world_retrieved
    assert retrieved is not None
    memory.forward(*batch(78),60,4)
    assert memory._world_retrieved is retrieved
    memory.abort_chunk()
    assert memory._world_retrieved is None


def test_relax_descriptor_storage_does_not_duplicate_full_key_cache():
    memory = Memory(preset('relax'), 10, freqs=freqs(dim=128))
    memory.forward(*batch(heads=10,dim=128),0,4,clean=True)
    memory.finalize_clean()
    assert memory.history.pre.shape == (1,3,1,128)
    assert memory.history.pre.numel()*4 < memory.history.k.numel()*4/10
