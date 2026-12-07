"""Append already group-ordered observations without sorting existing nodes."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["L0", "L1", "L2", "L3", "A0", "A1", "A2", "A3"])
def _append(
    K,
    V,
    C,
    D,
    T,
    P,
    W,
    OK,
    OV,
    OC,
    OD,
    OT,
    OP,
    OW,
    NK,
    NV,
    POS,
    UNMATCHED,
    L0,
    L1,
    L2,
    L3,
    A0,
    A1,
    A2,
    A3,
    KD: tl.constexpr,
    VD: tl.constexpr,
    Q: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
):
    g = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
    if g == 0:
        old = 0
        add = 0
        n = L0
        a = A0
    elif g == 1:
        old = L0
        add = A0
        n = L1
        a = A1
    elif g == 2:
        old = L0 + L1
        add = A0 + A1
        n = L2
        a = A2
    else:
        old = L0 + L1 + L2
        add = A0 + A1 + A2
        n = L3
        a = A3
    dst = old + add + r
    src = old + r
    valid = r < n + a
    prior = r < n
    token = tl.load(UNMATCHED + add + r - n, valid & ~prior, other=0)
    position = tl.load(POS + token % Q, valid & ~prior, other=0)
    d = tl.arange(0, B)
    k = tl.load(
        K + src[:, None] * KD + d[None, :],
        (valid & prior)[:, None] & (d[None, :] < KD),
        other=0,
    )
    nk = tl.load(
        NK + token[:, None] * KD + d[None, :],
        (valid & ~prior)[:, None] & (d[None, :] < KD),
        other=0,
    )
    v = tl.load(
        V + src[:, None] * VD + d[None, :],
        (valid & prior)[:, None] & (d[None, :] < VD),
        other=0,
    )
    nv = tl.load(
        NV + token[:, None] * VD + d[None, :],
        (valid & ~prior)[:, None] & (d[None, :] < VD),
        other=0,
    )
    tl.store(
        OK + dst[:, None] * KD + d[None, :],
        tl.where(prior[:, None], k, nk),
        valid[:, None] & (d[None, :] < KD),
    )
    tl.store(
        OV + dst[:, None] * VD + d[None, :],
        tl.where(prior[:, None], v, nv),
        valid[:, None] & (d[None, :] < VD),
    )
    count = tl.load(C + src, valid & prior, other=1)
    dispersion = tl.load(D + src, valid & prior, other=0)
    seen = tl.load(T + src, valid & prior, other=0)
    representative = tl.load(P + src, valid & prior, other=0)
    quality = tl.load(W + src, valid & prior, other=1)
    tl.store(OC + dst, count, valid)
    tl.store(OD + dst, dispersion, valid)
    tl.store(OT + dst, tl.where(prior, seen, position), valid)
    tl.store(OP + dst, tl.where(prior, representative, position), valid)
    tl.store(OW + dst, quality, valid)


def append_grouped(arena, lengths, added, kd, vd, pos, unmatched):
    from .batched_selector import FIELDS

    if not sum(added):
        return
    old = [getattr(arena, n) for n in FIELDS]
    total = sum(lengths) + sum(added)
    out = [t.new_empty((total, *t.shape[1:])) for t in old]
    _append[4, triton.cdiv(max((n + a for n, a in zip(lengths, added))), 16)](
        *old,
        *out,
        kd,
        vd,
        pos,
        unmatched,
        *lengths,
        *added,
        kd.shape[1],
        vd.shape[1],
        len(pos),
        16,
        triton.next_power_of_2(max(kd.shape[1], vd.shape[1])),
        num_warps=4,
    )
    for name, tensor in zip(FIELDS, out):
        setattr(arena, name, tensor)
    arena.total_opened += sum(added)
    arena._node_storage = {}
    arena._node_capacity = 0
