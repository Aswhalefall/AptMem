"""Real two-process CPU Gloo check of head-shard reduction and memory outputs."""
import datetime
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from baselines.config import preset
from baselines.kernels import HeadCollective, world_compress_indices, relax_select, participative_scores
from baselines.memory import Memory
from .helpers import batch, freqs


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=45))
    try:
        coll = HeadCollective(dist.group.WORLD)
        solo = HeadCollective()
        q, pre, k, v = batch(heads=4, cf=8)
        local = lambda t: t[:, :, rank*2:(rank+1)*2].contiguous()
        for pooled in (False, True):
            a = world_compress_indices(local(k[:, :12]), 3, 4, .5, pooled, coll)
            b = world_compress_indices(k[:, :12], 3, 4, .5, pooled, solo)
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(relax_select(local(pre), 4, 2, 1, 1, 4, 2., coll),
                                   relax_select(pre, 4, 2, 1, 1, 4, 2., solo))
        torch.testing.assert_close(participative_scores(local(q), local(k), coll),
                                   participative_scores(q, k, solo), rtol=1e-5, atol=1e-5)
        for method in ('relax', 'worldkv', 'deep_forcing'):
            config = preset(method, window_frames=9, sink_frames=2, bank_frames=12,
                            pc_budget_frames=7, pc_recent_frames=4, retrieval_frames=3)
            poses = torch.eye(4).repeat(12,1,1)
            poses[:, 0, 3] = torch.arange(12).remainder(5)
            full = Memory(config, 4, freqs=freqs(), poses=poses)
            shard = Memory(config, 2, freqs=freqs(), poses=poses, collective=coll, rank=rank)
            for i in range(9):
                tensors = batch(i+200, heads=4)
                for clean in (False, True):
                    expected = full.forward(*tensors, i*12, 4, clean=clean)
                    actual = shard.forward(*(local(t) for t in tensors), i*12, 4, clean=clean)
                    torch.testing.assert_close(actual, local(expected), rtol=1e-5, atol=1e-5)
                full.finalize_clean(); shard.finalize_clean()
                torch.testing.assert_close(full.history.ids, shard.history.ids)
    finally:
        dist.destroy_process_group()


def test_real_two_rank_head_shards(tmp_path):
    mp.spawn(worker, args=(str(tmp_path/'gloo'),), nprocs=2, join=True)
