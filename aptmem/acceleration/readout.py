"""Exact value fusion; the FlashAttention-2 calls and LSE arithmetic are unchanged."""

import math
import torch
import triton
from aptmem.readout import ReadStats, read as reference_read
from .readout_fused import combine, weights
from .anchor_parallel import _join_two


def read(q, current, recent, old, banks, anchor, mode, training=False, alpha=1.0):
    if training or not q.is_cuda or q.shape[0] != 1 or len(banks) > 8:
        return reference_read(
            q, current, recent, old, banks, anchor, mode, training, alpha
        )
    if torch.is_grad_enabled():
        raise RuntimeError("Accelerated readout is inference-only")
    from flash_attn.flash_attn_interface import _flash_attn_forward

    def stats(k, v, bias=0.0):
        if k is None or not k.shape[1]:
            return ReadStats(
                torch.zeros_like(q),
                q.new_full(
                    (1, q.shape[2], q.shape[1]), -torch.inf, dtype=torch.float32
                ),
            )
        out, z, _, _ = _flash_attn_forward(
            q, k, v, 0.0, q.shape[-1] ** -0.5, False, -1, -1, 0.0, None, False
        )
        return ReadStats(out, z + bias)

    local = stats(*(torch.cat((anchor[j], recent[j], current[j]), 1) for j in (0, 1)))
    if mode == 1:
        o = stats(*old)
        w, _ = weights([o.logz, local.logz])
        out = torch.empty_like(local.value)
        _join_two[(triton.cdiv(out.numel(), 256),)](
            o.value, local.value, w, out, *q.shape[1:], 256, enable_fp_fusion=False
        )
        return out
    parts = (
        [stats(k, v, math.log(n / k.shape[1]) + math.log(alpha)) for k, v, n in banks]
        if alpha > 0
        else []
    )
    return combine(mode, parts, local, stats(*old) if mode == 3 else None)
