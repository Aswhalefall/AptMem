"""One variable-length FA call for four independent O head groups.

No masked padding, cross-group softmax, or change of real token order. The
same per-group K/V arrays produced by gather can be viewed without copying.
"""

from typing import NamedTuple
import torch
from aptmem.readout import ReadStats


class PackedOld(NamedTuple):
    k: torch.Tensor
    v: torch.Tensor
    cu_old: torch.Tensor
    cu_q: torch.Tensor
    cu_full: torch.Tensor
    lengths: tuple
    q_tokens: int
    local_tokens: int


def join_ragged(parts):
    first = parts[0]
    offset = first.storage_offset()
    cursor = 0
    shared = True
    for p in parts:
        shared &= (
            p.shape[0] == 1
            and p.shape[2:] == (10, 128)
            and (p.stride()[1:] == (1280, 128, 1))
            and (p.untyped_storage().data_ptr() == first.untyped_storage().data_ptr())
            and (p.storage_offset() == offset + cursor * 1280)
        )
        cursor += p.shape[1]
    if shared:
        return first.as_strided((cursor, 10, 128), (1280, 128, 1), offset)
    return torch.cat([p[0] for p in parts], 0)


def read_old(q, packed):
    from flash_attn.flash_attn_interface import _flash_attn_varlen_forward

    assert q.shape == (1, packed.q_tokens, 40, 128)
    qg = (
        q[0]
        .reshape(packed.q_tokens, 4, 10, 128)
        .permute(1, 0, 2, 3)
        .contiguous()
        .view(-1, 10, 128)
    )
    k, v, cu = (packed.k, packed.v, packed.cu_old)
    maxk = max(packed.lengths)
    out, z, _, _ = _flash_attn_varlen_forward(
        qg,
        k,
        v,
        packed.cu_q,
        cu,
        packed.q_tokens,
        maxk,
        0.0,
        128 ** (-0.5),
        False,
        -1,
        -1,
        0.0,
        None,
        False,
    )
    out = (
        out.view(4, packed.q_tokens, 10, 128)
        .permute(1, 0, 2, 3)
        .reshape(1, packed.q_tokens, 40, 128)
    )
    assert z.shape == (10, 4 * packed.q_tokens)
    z = (
        z.reshape(10, 4, packed.q_tokens)
        .permute(1, 0, 2)
        .reshape(1, 40, packed.q_tokens)
    )
    return ReadStats(out, z + 0.0)
