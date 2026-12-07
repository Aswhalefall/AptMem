"""Sort-free bounded collision updates; keep canonical normalization kernels.

The configured collision cap is four. Each node's first accepted query owns
its update and accumulates its <=4 observations in original token order, just
like the reference stable-sort/segment_reduce. No floating-point atomic adds.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prepare(
    IDS,
    SCORE,
    ACCEPT,
    KD,
    VD,
    POS,
    K,
    V,
    C,
    D,
    T,
    NK,
    NV,
    NI,
    NC,
    ND,
    NT,
    N: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    SS: tl.constexpr,
    CAP: tl.constexpr,
    B: tl.constexpr,
    Q: tl.constexpr,
):
    g = tl.program_id(0)
    row = tl.program_id(1)
    out = g * N + row
    cols = tl.arange(0, Q)
    f = tl.arange(0, B)
    node = tl.load(IDS + out)
    accepted = tl.load(ACCEPT + out)
    ids = tl.load(IDS + g * N + cols, cols < N, other=-1)
    aa = tl.load(ACCEPT + g * N + cols, cols < N, other=0)
    same = aa & (ids == node) & (cols < N)
    first = tl.min(tl.where(same, cols, 2147483647), 0)
    leader = accepted & (first == row)
    tl.store(NI + out, tl.where(leader, node, -1))
    sk = tl.full((B,), 0, tl.float32)
    sv = tl.full((B,), 0, tl.float32)
    if leader:
        previous = -1
        hits = 0
        residual = 0.0
        latest = -1
        for _ in tl.static_range(CAP):
            source = tl.min(tl.where(same & (cols > previous), cols, 2147483647), 0)
            exists = source != 2147483647
            k = tl.load(KD + (g * N + source) * DK + f, exists & (f < DK), other=0).to(
                tl.float32
            )
            v = tl.load(VD + (g * N + source) * DV + f, exists & (f < DV), other=0).to(
                tl.float32
            )
            score = tl.load(SCORE + (g * N + source) * SS, exists, other=1).to(
                tl.float32
            )
            position = tl.load(POS + source, exists, other=-1)
            sk = sk + k
            sv = sv + v
            residual = residual + (1.0 - score)
            hits += exists.to(tl.int32)
            latest = tl.maximum(latest, position)
            previous = source
        count = tl.load(C + node)
        old = count.to(tl.float32)
        oldk = tl.load(K + node * DK + f, f < DK, other=0).to(tl.float32)
        oldv = tl.load(V + node * DV + f, f < DV, other=0).to(tl.float32)
        sk = oldk * old + sk
        sv = oldv * old + sv
        disp = tl.load(D + node)
        denom = old + hits.to(tl.float32)
        disp = tl.div_rn(disp * old + residual, denom)
        seen = tl.maximum(tl.load(T + node), latest)
        tl.store(NC + out, count + hits)
        tl.store(ND + out, disp)
        tl.store(NT + out, seen)
    tl.store(NK + out * DK + f, sk, f < DK)
    tl.store(NV + out * DV + f, sv, f < DV)


@triton.jit
def _scatter(
    K,
    V,
    C,
    D,
    T,
    NK,
    NV,
    NI,
    NC,
    ND,
    NT,
    DK: tl.constexpr,
    DV: tl.constexpr,
    ROWS: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    f = tl.arange(0, B)
    node = tl.load(NI + rows, rows < ROWS, other=-1)
    valid = (rows < ROWS) & (node >= 0)
    k = tl.load(
        NK + rows[:, None] * DK + f[None, :],
        valid[:, None] & (f[None, :] < DK),
        other=0,
    )
    v = tl.load(
        NV + rows[:, None] * DV + f[None, :],
        valid[:, None] & (f[None, :] < DV),
        other=0,
    )
    tl.store(K + node[:, None] * DK + f[None, :], k, valid[:, None] & (f[None, :] < DK))
    tl.store(V + node[:, None] * DV + f[None, :], v, valid[:, None] & (f[None, :] < DV))
    count = tl.load(NC + rows, valid, other=0)
    disp = tl.load(ND + rows, valid, other=0)
    seen = tl.load(NT + rows, valid, other=0)
    tl.store(C + node, count, valid)
    tl.store(D + node, disp, valid)
    tl.store(T + node, seen, valid)


@triton.jit
def _scatter_combined(
    CACHE, VALUES, IDS, ROWS: tl.constexpr, D: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    node = tl.load(IDS + row)
    value = tl.load(VALUES + row * D + col, (node >= 0) & (col < D), other=0)
    tl.store(CACHE + node * D + col, value, (node >= 0) & (col < D))


def merge_nodes(
    arena, ids, scores, accepted, kd, vd, pos, matched_count, *, combined_cache=None
):
    if not matched_count:
        return
    c = arena.config
    cap = c.latent_tree_max_merges_per_node_per_batch
    assert (
        c.latent_tree_representative_strategy == "oldest"
        and c.latent_tree_representatives == 1
    )
    assert 0 < cap <= 4 and len(pos) <= 512
    n = len(pos)
    dk, dv = (kd.shape[1], vd.shape[1])
    nk = torch.empty(kd.shape, device=kd.device, dtype=torch.float32)
    nv = torch.empty(vd.shape, device=vd.device, dtype=torch.float32)
    ni = torch.empty_like(ids)
    nc = torch.empty_like(ids)
    nd = torch.empty(ids.shape, device=ids.device)
    nt = torch.empty_like(ids)
    block = triton.next_power_of_2(max(dk, dv))
    _prepare[4, n](
        ids,
        scores,
        accepted,
        kd,
        vd,
        pos,
        arena.k_centroids,
        arena.v_centroids,
        arena.counts,
        arena.dispersion,
        arena.last_seen,
        nk,
        nv,
        ni,
        nc,
        nd,
        nt,
        n,
        dk,
        dv,
        scores.stride(0),
        cap,
        block,
        triton.next_power_of_2(n),
        enable_fp_fusion=False,
    )
    nk = F.normalize(nk, dim=-1, eps=1e-06)
    nv = F.normalize(nv, dim=-1, eps=1e-06)
    _scatter[triton.cdiv(4 * n, 16),](
        arena.k_centroids,
        arena.v_centroids,
        arena.counts,
        arena.dispersion,
        arena.last_seen,
        nk,
        nv,
        ni,
        nc,
        nd,
        nt,
        dk,
        dv,
        4 * n,
        block,
        16,
    )
    if combined_cache is not None:
        values = arena._combined(
            nk.to(arena.k_centroids.dtype), nv.to(arena.v_centroids.dtype)
        )
        _scatter_combined[4 * n,](
            combined_cache,
            values,
            ni,
            4 * n,
            values.shape[1],
            triton.next_power_of_2(values.shape[1]),
            num_warps=4,
        )
    arena.total_merged += matched_count
