"""Fused real-KV gather from four old/new pairs, without materializing concatenations."""

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "ON0",
        "ON1",
        "ON2",
        "ON3",
        "SN0",
        "SN1",
        "SN2",
        "SN3",
        "OFF0",
        "OFF1",
        "OFF2",
        "OFF3",
    ]
)
def _gather(
    OK0,
    OK1,
    OK2,
    OK3,
    OV0,
    OV1,
    OV2,
    OV3,
    NK0,
    NK1,
    NK2,
    NK3,
    NV0,
    NV1,
    NV2,
    NV3,
    I0,
    I1,
    I2,
    I3,
    OUTK,
    OUTV,
    ON0,
    ON1,
    ON2,
    ON3,
    SN0,
    SN1,
    SN2,
    SN3,
    OFF0,
    OFF1,
    OFF2,
    OFF3,
    O00: tl.constexpr,
    O01: tl.constexpr,
    O02: tl.constexpr,
    O10: tl.constexpr,
    O11: tl.constexpr,
    O12: tl.constexpr,
    O20: tl.constexpr,
    O21: tl.constexpr,
    O22: tl.constexpr,
    O30: tl.constexpr,
    O31: tl.constexpr,
    O32: tl.constexpr,
    N00: tl.constexpr,
    N01: tl.constexpr,
    N02: tl.constexpr,
    N10: tl.constexpr,
    N11: tl.constexpr,
    N12: tl.constexpr,
    N20: tl.constexpr,
    N21: tl.constexpr,
    N22: tl.constexpr,
    N30: tl.constexpr,
    N31: tl.constexpr,
    N32: tl.constexpr,
    OUTSTRIDE: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(1)
    x = tl.program_id(0) * B + tl.arange(0, B)
    row = x // 1280
    head = x % 1280 // 128
    dim = x % 128
    if r == 0:
        active = row < SN0
        index = tl.load(I0 + row, active, other=0)
        old = index < ON0
        a = tl.load(OK0 + index * O00 + head * O01 + dim * O02, active & old, other=0)
        b = tl.load(OV0 + index * O00 + head * O01 + dim * O02, active & old, other=0)
        idx = index - ON0
        c = tl.load(NK0 + idx * N00 + head * N01 + dim * N02, active & ~old, other=0)
        d = tl.load(NV0 + idx * N00 + head * N01 + dim * N02, active & ~old, other=0)
        dst = OFF0 + row * OUTSTRIDE + head * 128 + dim
        tl.store(OUTK + dst, tl.where(old, a, c), active)
        tl.store(OUTV + dst, tl.where(old, b, d), active)
    if r == 1:
        active = row < SN1
        index = tl.load(I1 + row, active, other=0)
        old = index < ON1
        a = tl.load(OK1 + index * O10 + head * O11 + dim * O12, active & old, other=0)
        b = tl.load(OV1 + index * O10 + head * O11 + dim * O12, active & old, other=0)
        idx = index - ON1
        c = tl.load(NK1 + idx * N10 + head * N11 + dim * N12, active & ~old, other=0)
        d = tl.load(NV1 + idx * N10 + head * N11 + dim * N12, active & ~old, other=0)
        dst = OFF1 + row * OUTSTRIDE + head * 128 + dim
        tl.store(OUTK + dst, tl.where(old, a, c), active)
        tl.store(OUTV + dst, tl.where(old, b, d), active)
    if r == 2:
        active = row < SN2
        index = tl.load(I2 + row, active, other=0)
        old = index < ON2
        a = tl.load(OK2 + index * O20 + head * O21 + dim * O22, active & old, other=0)
        b = tl.load(OV2 + index * O20 + head * O21 + dim * O22, active & old, other=0)
        idx = index - ON2
        c = tl.load(NK2 + idx * N20 + head * N21 + dim * N22, active & ~old, other=0)
        d = tl.load(NV2 + idx * N20 + head * N21 + dim * N22, active & ~old, other=0)
        dst = OFF2 + row * OUTSTRIDE + head * 128 + dim
        tl.store(OUTK + dst, tl.where(old, a, c), active)
        tl.store(OUTV + dst, tl.where(old, b, d), active)
    if r == 3:
        active = row < SN3
        index = tl.load(I3 + row, active, other=0)
        old = index < ON3
        a = tl.load(OK3 + index * O30 + head * O31 + dim * O32, active & old, other=0)
        b = tl.load(OV3 + index * O30 + head * O31 + dim * O32, active & old, other=0)
        idx = index - ON3
        c = tl.load(NK3 + idx * N30 + head * N31 + dim * N32, active & ~old, other=0)
        d = tl.load(NV3 + idx * N30 + head * N31 + dim * N32, active & ~old, other=0)
        dst = OFF3 + row * OUTSTRIDE + head * 128 + dim
        tl.store(OUTK + dst, tl.where(old, a, c), active)
        tl.store(OUTV + dst, tl.where(old, b, d), active)


def gather_pairs(old_k, old_v, new_k, new_v, indices, *, rank_major=False):
    assert len(indices) == 4
    ns = tuple((len(x) for x in indices))
    oldn = tuple((0 if x is None else x.shape[1] for x in old_k))
    oks = tuple((x if x is not None else new_k[r] for r, x in enumerate(old_k)))
    ovs = tuple((x if x is not None else new_v[r] for r, x in enumerate(old_v)))
    for k, v in zip((*oks, *new_k), (*ovs, *new_v)):
        if k.stride() != v.stride() or k.shape != v.shape or k.shape[2:] != (10, 128):
            raise ValueError("Unsupported K/V strides or head shape")
    interleaved = len(set(ns)) == 1 and (not rank_major)
    shape = (1, ns[0], 40, 128) if interleaved else (sum(ns), 10, 128)
    outk = new_k[0].new_empty(shape)
    outv = torch.empty_like(outk)
    offsets = tuple((r * 1280 if interleaved else sum(ns[:r]) * 1280 for r in range(4)))
    if max(ns):
        _gather[triton.cdiv(max(ns) * 1280, 1024), 4](
            *oks,
            *ovs,
            *new_k,
            *new_v,
            *indices,
            outk,
            outv,
            *oldn,
            *ns,
            *offsets,
            *(s for x in oks for s in x.stride()[1:]),
            *(s for x in new_k for s in x.stride()[1:]),
            5120 if interleaved else 1280,
            1024,
        )
    if interleaved:
        return [
            (outk[:, :, r * 10 : (r + 1) * 10], outv[:, :, r * 10 : (r + 1) * 10])
            for r in range(4)
        ]
    return [(k[None], v[None]) for k, v in zip(outk.split(ns), outv.split(ns))]
