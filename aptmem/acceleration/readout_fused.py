"""Per-device readout: independent bank batching and exact value fusion.

Bank boundaries/masses and every log-normalizer retain the canonical ATen
operations. The Triton kernel performs the same ordered FP32 multiplies/adds,
with FMA disabled, and only casts the final result. It never coalesces banks
into one softmax or changes the O/P mixture. See the numerical gates in tests/test_acceleration.py.
"""

import math
import torch
import triton
import triton.language as tl
from aptmem.readout import ReadStats


def flash_raw(q, k, v):
    from flash_attn.flash_attn_interface import _flash_attn_forward

    if k is None or k.shape[1] == 0:
        return ReadStats(
            torch.zeros_like(q),
            q.new_full(
                (q.shape[0], q.shape[2], q.shape[1]), -torch.inf, dtype=torch.float32
            ),
        )
    out, lse, _, _ = _flash_attn_forward(
        q, k, v, 0.0, q.shape[-1] ** (-0.5), False, -1, -1, 0.0, None, False
    )
    return ReadStats(out, lse + 0.0)


def weights(logzs):
    """Identical to canonical merge's log-space path, including empty inputs."""
    zs = torch.stack(logzs, -1)
    valid = torch.isfinite(zs).any(-1)
    safe = torch.where(valid[..., None], zs, torch.zeros_like(zs))
    z = safe.logsumexp(-1)
    return (torch.exp(zs - z[..., None]), z.masked_fill(~valid, -torch.inf))


@triton.jit
def _values(
    P0,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    LOCAL,
    OLD,
    WP,
    WM,
    WF,
    OUT,
    Q: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    HAS_OLD: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < Q * H * D
    token = i // (H * D)
    head = i // D % H
    z = head * Q + token
    p = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(N):
        if j == 0:
            part = P0
        elif j == 1:
            part = P1
        elif j == 2:
            part = P2
        elif j == 3:
            part = P3
        elif j == 4:
            part = P4
        elif j == 5:
            part = P5
        elif j == 6:
            part = P6
        else:
            part = P7
        value = tl.load(part + i, valid, other=0).to(tl.float32)
        w = tl.load(WP + z * N + j, valid, other=0)
        product = value * w
        p = p + product
    if HAS_OLD:
        old = tl.load(OLD + i, valid, other=0).to(tl.float32)
        wo = tl.load(WM + z * 2, valid, other=0)
        wp = tl.load(WM + z * 2 + 1, valid, other=0)
        op = old * wo
        op = 0.0 + op
        op = op + p * wp
    else:
        op = p
    local = tl.load(LOCAL + i, valid, other=0).to(tl.float32)
    wh = tl.load(WF + z * 2, valid, other=0)
    wl = tl.load(WF + z * 2 + 1, valid, other=0)
    result = op * wh
    result = 0.0 + result
    result = result + local * wl
    tl.store(OUT + i, result, valid)


def combine(policy, parts, local, old=None):
    """Fuse value arithmetic only; keep the nested normalization/rounding tree."""
    assert policy in (2, 3) and local.value.shape[0] == 1
    if len(parts) > 8:
        from aptmem.readout import merge, ogs

        fp = lambda x: ReadStats(x.value.float(), x.logz)
        p = merge([fp(x) for x in parts])
        return (
            merge([p, fp(local)]) if policy == 2 else ogs(fp(old), p, fp(local))
        ).value.to(local.value.dtype)
    if parts:
        wp, pz = weights([p.logz for p in parts])
    else:
        wp = local.logz
        pz = torch.full_like(local.logz, -torch.inf)
    wm = local.logz
    if policy == 3:
        op = torch.full_like(old.logz, math.log(0.5)).masked_fill(
            ~torch.isfinite(old.logz), -torch.inf
        )
        pp = torch.full_like(pz, math.log(0.5)).masked_fill(
            ~torch.isfinite(pz), -torch.inf
        )
        valid = torch.isfinite(op) | torch.isfinite(pp)
        norm = torch.logaddexp(
            torch.where(valid, op, torch.zeros_like(op)),
            torch.where(valid, pp, torch.zeros_like(pp)),
        )
        wm, hz = weights([old.logz + op - norm, pz + pp - norm])
    else:
        hz = pz
    wf, _ = weights([hz, local.logz])
    q, h, d = local.value.shape[1:]
    assert local.value.is_contiguous() and all((p.value.is_contiguous() for p in parts))
    assert old is None or old.value.is_contiguous()
    result = torch.empty_like(local.value)
    pointers = [p.value for p in parts] + [local.value] * (8 - len(parts))
    _values[triton.cdiv(q * h * d, 256),](
        *pointers,
        local.value,
        old.value if old is not None else local.value,
        wp,
        wm,
        wf,
        result,
        q,
        h,
        d,
        len(parts),
        policy == 3,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result
