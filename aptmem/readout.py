from dataclasses import dataclass
import math
import torch


@dataclass
class ReadStats:
    value: torch.Tensor  # [B,Q,H,D]
    logz: torch.Tensor


def read_stats(q, k, v, bias=0.0):
    with torch.autocast(device_type=q.device.type, enabled=False):
        if k is None or k.shape[1] == 0:
            return ReadStats(
                torch.zeros_like(q, dtype=torch.float32),
                q.new_full(
                    (q.shape[0], q.shape[2], q.shape[1]),
                    -torch.inf,
                    dtype=torch.float32,
                ),
            )
        score = (
            q.float().transpose(1, 2)
            @ k.float().transpose(1, 2).transpose(-1, -2)
            / math.sqrt(q.shape[-1])
        )
        score = score + bias
        return ReadStats(
            (score.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2),
            score.logsumexp(-1),
        )


def merge(parts):
    if not parts:
        raise ValueError("need a shape-bearing empty partition")
    zs = torch.stack([x.logz for x in parts], -1)
    valid = torch.isfinite(zs).any(-1)
    safe = torch.where(valid[..., None], zs, torch.zeros_like(zs))
    z = safe.logsumexp(-1)
    weights = torch.exp(zs - z[..., None])
    value = sum(
        p.value * weights[..., i].transpose(1, 2)[..., None]
        for i, p in enumerate(parts)
    )
    return ReadStats(value, z.masked_fill(~valid, -torch.inf))


def mix_oldest_plrm(o, p, pi=0.5):
    if not 0 <= pi <= 1:
        raise ValueError("invalid prior")
    if pi == 0:
        return o
    if pi == 1:
        return p
    op = torch.full_like(o.logz, math.log(1 - pi)).masked_fill(
        ~torch.isfinite(o.logz), -torch.inf
    )
    pp = torch.full_like(p.logz, math.log(pi)).masked_fill(
        ~torch.isfinite(p.logz), -torch.inf
    )
    valid = torch.isfinite(op) | torch.isfinite(pp)
    norm = torch.logaddexp(
        torch.where(valid, op, torch.zeros_like(op)),
        torch.where(valid, pp, torch.zeros_like(pp)),
    )
    return merge(
        [ReadStats(o.value, o.logz + op - norm), ReadStats(p.value, p.logz + pp - norm)]
    )


def ogs(o, p, local, pi=0.5):
    return merge([mix_oldest_plrm(o, p, pi), local])


def flash_stats(q, k, v, bias=0.0):
    from flash_attn.flash_attn_interface import _flash_attn_forward

    if k is None or k.shape[1] == 0:
        return read_stats(q, None, None)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise RuntimeError("Inference only: do not silently detach training gradients")
    assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.bfloat16, torch.float16)
    out, lse, _, _ = _flash_attn_forward(
        q, k, v, 0.0, q.shape[-1] ** -0.5, False, -1, -1, 0.0, None, False
    )
    return ReadStats(out.float(), lse + bias)


def read(q, current, recent, old, banks, anchor, mode, training=False, alpha=1.0):
    if training:
        raise ValueError("This package is inference-only")
    stats = flash_stats
    if not q.is_cuda:
        stats = read_stats
    base_stats = stats

    def stats(qq, k, v, bias=0.0):
        return (
            read_stats(qq, None, None)
            if k is None or not k.shape[1]
            else base_stats(qq, k, v, bias)
        )

    exact = tuple(torch.cat((anchor[j], recent[j], current[j]), 1) for j in (0, 1))
    local = stats(q, *exact)
    if mode == 1:
        return merge([stats(q, *old), local]).value.to(q.dtype)
    parts = (
        [
            stats(q, k, v, math.log(n / k.shape[1]) + math.log(alpha))
            for k, v, n in banks
        ]
        if alpha > 0
        else []
    )
    p = merge(parts) if parts else read_stats(q, None, None)
    return (
        merge([p, local]) if mode == 2 else ogs(stats(q, *old), p, local, 0.5)
    ).value.to(q.dtype)
