"""Exact stable per-group collision cap in one launch for 512-token batches."""

import torch
import triton
import triton.language as tl


@triton.jit
def _limit(
    NODES,
    SCORES,
    ACCEPT,
    OUT,
    N: tl.constexpr,
    CAP: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
    SI: tl.constexpr,
    SS: tl.constexpr,
    SA: tl.constexpr,
):
    group = tl.program_id(0)
    rows = tl.program_id(1) * R + tl.arange(0, R)
    cols = tl.arange(0, C)
    nr = tl.load(NODES + (group * N + rows) * SI, rows < N, other=-1)
    nc = tl.load(NODES + (group * N + cols) * SI, cols < N, other=-2)
    sr = tl.load(SCORES + (group * N + rows) * SS, rows < N, other=0)
    sc = tl.load(SCORES + (group * N + cols) * SS, cols < N, other=0)
    ar = tl.load(ACCEPT + (group * N + rows) * SA, rows < N, other=0)
    ac = tl.load(ACCEPT + (group * N + cols) * SA, cols < N, other=0)
    higher = (sc[None, :] > sr[:, None]) | (sc[None, :] == sr[:, None]) & (
        cols[None, :] < rows[:, None]
    )
    rank = tl.sum((ac[None, :] & (nc[None, :] == nr[:, None]) & higher).to(tl.int32), 1)
    tl.store(OUT + group * N + rows, ar & (rank < CAP), rows < N)


def limit_collisions(node_ids, scores, accepted, maximum, groups=4):
    if maximum <= 0:
        return accepted
    if node_ids.numel() % groups:
        raise ValueError("Unequal query groups")
    n = node_ids.numel() // groups
    if n > 512:
        raise ValueError("Fused cap supports the original <=512 token batch")
    out = torch.empty(accepted.shape, dtype=accepted.dtype, device=accepted.device)
    if n:
        _limit[groups, triton.cdiv(n, 8)](
            node_ids,
            scores,
            accepted,
            out,
            n,
            maximum,
            triton.next_power_of_2(n),
            8,
            node_ids.stride(0),
            scores.stride(0),
            accepted.stride(0),
        )
    return out


@triton.jit
def _gate(
    IDS,
    SCORES,
    SECOND,
    KS,
    VS,
    DISP,
    x,
    N: tl.constexpr,
    SS: tl.constexpr,
    MIN: tl.constexpr,
    MARGIN: tl.constexpr,
    KMIN: tl.constexpr,
    VMIN: tl.constexpr,
    DMAX: tl.constexpr,
):
    valid = x < N
    ids = tl.load(IDS + x, valid, other=0)
    score = tl.load(SCORES + x * SS, valid, other=0)
    second = tl.load(SECOND + x * SS, valid, other=0)
    ks = tl.load(KS + x, valid, other=0)
    vs = tl.load(VS + x, valid, other=0)
    d = tl.load(DISP + ids, valid, other=0)
    margin = score - second >= MARGIN
    kok = ks >= KMIN
    vok = vs >= VMIN
    dok = d <= DMAX
    return (
        ids,
        score,
        valid & (score >= MIN) & margin & kok & vok & dok,
        margin,
        kok,
        vok,
        dok,
    )


@triton.jit
def _accept(
    IDS,
    SCORES,
    SECOND,
    KS,
    VS,
    DISP,
    OUT,
    COUNTERS,
    N: tl.constexpr,
    SS: tl.constexpr,
    CAP: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
    MIN: tl.constexpr,
    MARGIN: tl.constexpr,
    KMIN: tl.constexpr,
    VMIN: tl.constexpr,
    DMAX: tl.constexpr,
):
    g = tl.program_id(0)
    block = tl.program_id(1)
    r = block * R + tl.arange(0, R)
    col = tl.arange(0, C)
    ir, sr, ar, mr, kr, vr, dr = _gate(
        IDS + g * N,
        SCORES + g * N * SS,
        SECOND + g * N * SS,
        KS + g * N,
        VS + g * N,
        DISP,
        r,
        N,
        SS,
        MIN,
        MARGIN,
        KMIN,
        VMIN,
        DMAX,
    )
    ic, sc, ac, mc, kc, vc, dc = _gate(
        IDS + g * N,
        SCORES + g * N * SS,
        SECOND + g * N * SS,
        KS + g * N,
        VS + g * N,
        DISP,
        col,
        N,
        SS,
        MIN,
        MARGIN,
        KMIN,
        VMIN,
        DMAX,
    )
    higher = (sc[None, :] > sr[:, None]) | (sc[None, :] == sr[:, None]) & (
        col[None, :] < r[:, None]
    )
    rank = tl.sum((ac[None, :] & (ic[None, :] == ir[:, None]) & higher).to(tl.int32), 1)
    keep = ar & ((rank < CAP) | (CAP <= 0))
    tl.store(OUT + g * N + r, keep, r < N)
    offset = (g * tl.cdiv(N, R) + block) * 5
    tl.store(COUNTERS + offset, tl.sum((ar & ~keep).to(tl.int32), 0))
    tl.store(COUNTERS + offset + 1, tl.sum(((r < N) & ~mr).to(tl.int32), 0))
    tl.store(COUNTERS + offset + 2, tl.sum(((r < N) & ~kr).to(tl.int32), 0))
    tl.store(COUNTERS + offset + 3, tl.sum(((r < N) & ~vr).to(tl.int32), 0))
    tl.store(COUNTERS + offset + 4, tl.sum(((r < N) & ~dr).to(tl.int32), 0))


def accept_and_count(ids, scores, second, ks, vs, dispersion, config):
    n = ids.numel() // 4
    assert (
        0 < n <= 512
        and ids.is_contiguous()
        and ks.is_contiguous()
        and vs.is_contiguous()
    )
    assert scores.stride(0) == second.stride(0)
    out = torch.empty(ids.shape, device=ids.device, dtype=torch.bool)
    counters = torch.empty(
        (4, triton.cdiv(n, 8), 5), device=ids.device, dtype=torch.long
    )
    _accept[4, triton.cdiv(n, 8)](
        ids,
        scores,
        second,
        ks,
        vs,
        dispersion,
        out,
        counters,
        n,
        scores.stride(0),
        config.latent_tree_max_merges_per_node_per_batch,
        triton.next_power_of_2(n),
        8,
        config.latent_tree_min_similarity,
        config.latent_tree_min_margin,
        config.latent_tree_min_k_similarity,
        config.latent_tree_min_v_similarity,
        config.latent_tree_max_dispersion,
        enable_fp_fusion=False,
    )
    return (out, counters.sum(1))
