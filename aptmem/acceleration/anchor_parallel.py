"""Independent old and local softmax partitions for a pure O layer on one GPU."""

import torch
import triton
import triton.language as tl
from .readout_fused import flash_raw, weights
from .ragged_attention import PackedOld, join_ragged, read_old


@triton.jit
def _join_two(
    OLD,
    LOCAL,
    W,
    OUT,
    Q: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < Q * H * D
    z = (i // D % H * Q + i // (H * D)) * 2
    old = tl.load(OLD + i, valid, other=0).to(tl.float32)
    local = tl.load(LOCAL + i, valid, other=0).to(tl.float32)
    a = tl.load(W + z, valid, other=0)
    b = tl.load(W + z + 1, valid, other=0)
    tl.store(OUT + i, 0.0 + old * a + local * b, valid)


class AnchorRaggedO:

    def __init__(self, members):
        self.members = members
        self.snapshot = None

    def invalidate(self):
        self.snapshot = None

    def supports(self, q):
        return (
            q.is_cuda
            and q.dtype == torch.bfloat16
            and (q.shape == (1, 6032, 40, 128))
            and all((m.old_k is not None and m.old_k.shape[1] for m in self.members))
        )

    def prepare(self, nq):
        if self.snapshot is None:
            lengths = tuple((m.old_k.shape[1] for m in self.members))
            k, v = (
                join_ragged([getattr(m, "old_" + name) for m in self.members])
                for name in ("k", "v")
            )
            from itertools import accumulate

            cu_old = torch.tensor(
                [0, *accumulate(lengths)], device=k.device, dtype=torch.int32
            )
            cu_q = torch.arange(5, device=k.device, dtype=torch.int32) * nq
            recent = tuple(
                (
                    torch.cat([getattr(m, "recent_" + name) for m in self.members], 2)
                    for name in ("k", "v")
                )
            )
            self.snapshot = (
                PackedOld(k, v, cu_old, cu_q, cu_old, lengths, nq, 0),
                recent,
            )
        return self.snapshot

    def read_history(self, q, history):
        return read_old(q, history)

    @torch.no_grad()
    def __call__(self, q, post, value, alpha):
        history, recent = self.prepare(q.shape[1])
        old = self.read_history(q, history)
        local = flash_raw(
            q, torch.cat((recent[0], post), 1), torch.cat((recent[1], value), 1)
        )
        w, _ = weights([old.logz, local.logz])
        assert old.value.is_contiguous() and local.value.is_contiguous()
        y = torch.empty_like(local.value)
        _join_two[triton.cdiv(y.numel(), 256),](
            old.value, local.value, w, y, *q.shape[1:], 256, enable_fp_fusion=False
        )
        return y
