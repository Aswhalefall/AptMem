"""Pure-O inference buffers with bit-preserving Triton KV packing.

Immutable history is packed once per clean boundary. Only current KV is
replaced between reads, on the same stream as the consuming attention call.
No arithmetic on K/V, padding, head permutation or selector state changes.
"""

import triton
import triton.language as tl


@triton.jit
def _history(
    K0,
    K1,
    K2,
    K3,
    V0,
    V1,
    V2,
    V3,
    RK0,
    RK1,
    RK2,
    RK3,
    RV0,
    RV1,
    RV2,
    RV3,
    OK,
    OV,
    OLD: tl.constexpr,
    RECENT: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    O2: tl.constexpr,
    O3: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    R3: tl.constexpr,
    B: tl.constexpr,
):
    g = tl.program_id(1)
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // 1280
    col = i % 1280
    valid = row < OLD + RECENT
    prior = row < OLD
    if g == 0:
        k = K0
        v = V0
        rk = RK0
        rv = RV0
        os = O0
        rs = R0
    elif g == 1:
        k = K1
        v = V1
        rk = RK1
        rv = RV1
        os = O1
        rs = R1
    elif g == 2:
        k = K2
        v = V2
        rk = RK2
        rv = RV2
        os = O2
        rs = R2
    else:
        k = K3
        v = V3
        rk = RK3
        rv = RV3
        os = O3
        rs = R3
    a = tl.load(k + row * os + col, valid & prior, other=0)
    b = tl.load(v + row * os + col, valid & prior, other=0)
    c = tl.load(rk + (row - OLD) * rs + col, valid & ~prior, other=0)
    d = tl.load(rv + (row - OLD) * rs + col, valid & ~prior, other=0)
    dst = row * 5120 + g * 1280 + col
    tl.store(OK + dst, tl.where(prior, a, c), valid)
    tl.store(OV + dst, tl.where(prior, b, d), valid)


@triton.jit
def _current(
    K,
    V,
    OK,
    OV,
    N: tl.constexpr,
    OFFSET: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    VS: tl.constexpr,
    VH: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N * 5120
    token = i // 5120
    h = i // 128 % 40
    d = i % 128
    k = tl.load(K + token * KS + h * KH + d, valid, other=0)
    v = tl.load(V + token * VS + h * VH + d, valid, other=0)
    tl.store(OK + OFFSET * 5120 + i, k, valid)
    tl.store(OV + OFFSET * 5120 + i, v, valid)


def pack_history(fields, k, v, old, recent):
    assert len(fields) == 16 and all((x.stride()[2:] == (128, 1) for x in fields))
    assert all(
        (
            fields[i].stride() == fields[i + 4].stride()
            for i in (*range(4), *range(8, 12))
        )
    )
    _history[triton.cdiv((old + recent) * 1280, 1024), 4](
        *fields,
        k,
        v,
        old,
        recent,
        *(x.stride(1) for x in fields[:4]),
        *(x.stride(1) for x in fields[8:12]),
        1024,
    )
