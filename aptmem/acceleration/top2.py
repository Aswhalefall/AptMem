"""Exact CUDA top-2 reduction after unchanged per-group GEMMs.

Torch gathers the first two qualifying positions and its 32-wide small
bitonic sort swaps equal keys. Emulate that rule at BOTH local and 4-candidate
merge stages, including second-place IDs needed by subsequent tied tiles.
This is version-specific, explicitly opt-in, and validated against torch.topk.
No GEMM padding, altered accumulation, or approximation is involved.
"""

import threading
import torch
import triton
import triton.language as tl

_QUALIFIED = set()
_QUALIFYING = threading.local()
_QUALIFY_LOCK = threading.Lock()


def qualify_current_device():
    """Fail closed on new versions; run the adversarial GPU gate.

    Qualification is process/device local and only covers the explicitly
    ported Torch2.7.1 CUDA12.8 B200 combination. Other environments require a separate numerical qualification.
    """
    key = (
        torch.__version__,
        torch.cuda.current_device(),
        torch.cuda.get_device_capability(),
    )
    if key in _QUALIFIED:
        return
    if not (
        torch.__version__.split("+")[0] == "2.7.1"
        and torch.version.cuda == "12.8"
        and (key[2] == (10, 0))
    ):
        raise RuntimeError(f"Unqualified fused top-2 environment: {key}")
    from .validate_top2 import main

    with _QUALIFY_LOCK:
        if key in _QUALIFIED:
            return
        try:
            _QUALIFYING.active = True
            for pairwise in (False, True):
                main(pairwise=pairwise, group_full_tiles=True)
        finally:
            _QUALIFYING.active = False
        _QUALIFIED.add(key)


@triton.jit
def _max_key_first_index(ka, ia, kb, ib):
    take = (kb > ka) | (kb == ka) & (ib < ia)
    return (tl.maximum(ka, kb), tl.where(take, ib, ia))


@triton.jit
def _pair(x, index, valid, PAIRWISE: tl.constexpr = False):
    bits = x.to(tl.uint32, bitcast=True)
    key = tl.where(bits & 2147483648 != 0, ~bits, bits ^ 2147483648).to(tl.uint32)
    if PAIRWISE:
        first_key, p0 = tl.reduce(
            (tl.where(valid, key, 0), tl.where(valid, index, 2147483647)),
            0,
            _max_key_first_index,
        )
        remaining = valid & (index != p0)
        second_key, p1 = tl.reduce(
            (tl.where(remaining, key, 0), tl.where(remaining, index, 2147483647)),
            0,
            _max_key_first_index,
        )
    else:
        first_key = tl.max(tl.where(valid, key, 0), 0)
        p0 = tl.min(tl.where(valid & (key == first_key), index, 2147483647), 0)
        second_key = tl.max(tl.where(valid & (index != p0), key, 0), 0)
        p1 = tl.min(
            tl.where(valid & (index != p0) & (key == second_key), index, 2147483647), 0
        )
    first_bits = tl.where(
        first_key & 2147483648 != 0, first_key ^ 2147483648, ~first_key
    ).to(tl.uint32)
    second_bits = tl.where(
        second_key & 2147483648 != 0, second_key ^ 2147483648, ~second_key
    ).to(tl.uint32)
    first = first_bits.to(tl.float32, bitcast=True)
    second = tl.where(
        p1 != 2147483647, second_bits.to(tl.float32, bitcast=True), -float("inf")
    )
    tied = (first == second) & (p1 != 2147483647)
    return (
        tl.where(tied, second, first),
        tl.where(tied, p1, p0),
        tl.where(tied, first, second),
        tl.where(tied, p0, p1),
    )


@triton.jit(do_not_specialize=["N0", "N1", "N2", "N3", "OFFSET"])
def _reduce(
    S0,
    S1,
    S2,
    S3,
    BEST,
    IDS,
    N0,
    N1,
    N2,
    N3,
    OFFSET,
    Q: tl.constexpr,
    B: tl.constexpr,
    FIRST: tl.constexpr,
    PAIRWISE: tl.constexpr,
):
    g = tl.program_id(0)
    row = tl.program_id(1)
    if g == 0:
        ptr = S0
        n = N0
    elif g == 1:
        ptr = S1
        n = N1
    elif g == 2:
        ptr = S2
        n = N2
    else:
        ptr = S3
        n = N3
    if n > 0:
        j = tl.arange(0, B)
        x = tl.load(ptr + row * n + j, j < n, other=-float("inf")).to(tl.float32)
        a, ia, b, ib = _pair(x, j, j < n, PAIRWISE)
        ix = (g * Q + row) * 2
        if FIRST:
            old0 = -float("inf")
            old1 = -float("inf")
            id0 = -1
            id1 = -1
        else:
            old0 = tl.load(BEST + ix)
            old1 = tl.load(BEST + ix + 1)
            id0 = tl.load(IDS + ix)
            id1 = tl.load(IDS + ix + 1)
        c = tl.arange(0, 4)
        val = tl.where(c == 0, old0, tl.where(c == 1, old1, tl.where(c == 2, a, b)))
        ids = tl.where(
            c == 0,
            id0,
            tl.where(c == 1, id1, tl.where(c == 2, ia + OFFSET, ib + OFFSET)),
        )
        hi, hi_i, lo, lo_i = _pair(val, c, (c < 3) | (n > 1), PAIRWISE)
        hi_id = tl.sum(tl.where(c == hi_i, ids, 0), 0)
        lo_id = tl.sum(tl.where(c == lo_i, ids, 0), 0)
        tl.store(BEST + ix, hi)
        tl.store(BEST + ix + 1, lo)
        tl.store(IDS + ix, hi_id)
        tl.store(IDS + ix + 1, lo_id)


def reduce_tile(scores, best, ids, offset, *, pairwise=False):
    n = [s.shape[1] for s in scores]
    _reduce[4, best.shape[1]](
        *scores,
        best,
        ids,
        *n,
        offset,
        best.shape[1],
        triton.next_power_of_2(max(n)),
        offset == 0,
        pairwise,
        num_warps=4,
    )


def full_tile_scores(q, nodes, offsets, start, size):
    """Batch equal *real* tiles only; unequal tail tiles retain their old GEMMs."""
    steps = [offsets[i + 1] - offsets[i] for i in range(3)]
    if len(set(steps)) == 1:
        batch = nodes.as_strided(
            (4, size, nodes.shape[1]),
            (steps[0] * nodes.stride(0), nodes.stride(0), nodes.stride(1)),
            nodes.storage_offset() + (offsets[0] + start) * nodes.stride(0),
        )
    else:
        batch = torch.stack(
            [nodes[offsets[r] + start : offsets[r] + start + size] for r in range(4)]
        )
    return list(torch.bmm(q, batch.transpose(1, 2)).unbind())


def exact_top2(
    queries,
    nodes,
    lengths,
    query_block=512,
    node_block=4096,
    *,
    offsets=None,
    pairwise=False,
    group_full_tiles=False,
):
    if not queries.is_cuda:
        raise RuntimeError("Fused top-2 requires CUDA")
    if not getattr(_QUALIFYING, "active", False):
        qualify_current_device()
    if not all(lengths):
        raise ValueError("Bootstrap empty groups before fused search")
    if offsets is None:
        offsets = [0]
        for n in lengths:
            offsets.append(offsets[-1] + n)
    outputs = []
    for q0 in range(0, queries.shape[1], query_block):
        q = queries[:, q0 : q0 + query_block]
        best = torch.empty((4, q.shape[1], 2), device=q.device, dtype=torch.float32)
        ids = torch.empty_like(best, dtype=torch.int64)
        for n0 in range(0, max(lengths), node_block):
            if (
                group_full_tiles
                and node_block == 4096
                and (min(lengths) >= n0 + node_block)
            ):
                scores = full_tile_scores(q, nodes, offsets, n0, node_block)
            else:
                scores = [
                    q[r]
                    @ nodes[
                        offsets[r]
                        + min(n0, lengths[r]) : offsets[r]
                        + min(n0 + node_block, lengths[r])
                    ].T
                    for r in range(4)
                ]
            reduce_tile(scores, best, ids, n0, pairwise=pairwise)
        outputs.append((best, ids))
    best = torch.cat([x[0] for x in outputs], 1) if len(outputs) > 1 else outputs[0][0]
    ids = torch.cat([x[1] for x in outputs], 1) if len(outputs) > 1 else outputs[0][1]
    return (best[..., 0], ids[..., 0], best[..., 1])
