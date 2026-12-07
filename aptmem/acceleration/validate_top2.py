"""Adversarial score ties and ragged tiles before any backbone allocation."""

import torch
from .top2 import reduce_tile, exact_top2


def main(pairwise=False, group_full_tiles=False):
    gen = torch.Generator(device="cuda").manual_seed(765)
    cases = 0
    for q in (1, 31, 512):
        for ns in (
            (1, 2, 3, 4),
            (31, 32, 63, 64),
            (1508, 1509, 2048, 4096),
            (4096, 4096, 4096, 4096),
        ):
            for tied in (False, True):
                best = torch.empty(4, q, 2, device="cuda")
                ids = torch.empty_like(best, dtype=torch.long)
                rb = [torch.full((q, 2), -torch.inf, device="cuda") for _ in range(4)]
                ri = [
                    torch.full((q, 2), -1, device="cuda", dtype=torch.long)
                    for _ in range(4)
                ]
                for offset in (0, 4096, 8192):
                    scores = [
                        (
                            torch.randint(
                                -3, 4, (q, n), device="cuda", generator=gen
                            ).half()
                            if tied
                            else torch.randn(q, n, device="cuda", generator=gen).half()
                        )
                        for n in ns
                    ]
                    if tied:
                        for s in scores:
                            s[0] = 0
                    reduce_tile(scores, best, ids, offset, pairwise=pairwise)
                    for r, s in enumerate(scores):
                        v, i = s.float().topk(min(2, s.shape[1]), 1)
                        rb[r], order = torch.cat((rb[r], v), 1).topk(2, 1)
                        ri[r] = torch.cat((ri[r], i + offset), 1).gather(1, order)
                    assert torch.equal(best, torch.stack(rb)), (
                        "scores",
                        q,
                        ns,
                        tied,
                        offset,
                    )
                    assert torch.equal(ids, torch.stack(ri)), (
                        "ids",
                        q,
                        ns,
                        tied,
                        offset,
                        ids[0, :4].tolist(),
                        ri[0][:4].tolist(),
                    )
                    cases += 1
    from aptmem.tree import tiled_top2_similarity

    for lengths in ([1, 63, 3001, 8193], [6035, 6032, 6032, 6033]):
        q = torch.randn(4, 512, 96, device="cuda", generator=gen, dtype=torch.float16)
        n = torch.randn(
            sum(lengths), 96, device="cuda", generator=gen, dtype=torch.float16
        )
        result = exact_top2(
            q, n, lengths, pairwise=pairwise, group_full_tiles=group_full_tiles
        )
        offset = 0
        ref = []
        for r, size in enumerate(lengths):
            ref.append(tiled_top2_similarity(q[r], n[offset : offset + size]))
            offset += size
        for i, x in enumerate(result):
            assert torch.equal(x, torch.stack([v[i] for v in ref])), (
                "GEMM",
                i,
                lengths,
            )
    print(
        f"PASS {cases} top-2 score/index cases: tied/unique maxima, partial queries, multi-tile merge, ragged GEMMs",
        flush=True,
    )
    best = torch.empty(4, 4, 2, device="cuda")
    ids = torch.empty_like(best, dtype=torch.long)
    rb = [torch.full((4, 2), -torch.inf, device="cuda") for _ in range(4)]
    ri = [torch.full((4, 2), -1, device="cuda", dtype=torch.long) for _ in range(4)]
    for offset in (0, 4096):
        scores = [
            torch.tensor(
                [
                    [0.0, -0.0, 0.0, -0.0],
                    [-0.0, 0.0, -0.0, 0.0],
                    [-0.0, -0.0, -0.0, -0.0],
                    [-1.0, 0.0, -0.0, -2.0],
                ],
                device="cuda",
            ).half()
            for _ in range(4)
        ]
        reduce_tile(scores, best, ids, offset, pairwise=pairwise)
        for r, s in enumerate(scores):
            v, i = s.float().topk(2, 1)
            rb[r], order = torch.cat((rb[r], v), 1).topk(2, 1)
            ri[r] = torch.cat((ri[r], i + offset), 1).gather(1, order)
        assert torch.equal(ids, torch.stack(ri)), (
            "signed-zero indices",
            ids.tolist(),
            torch.stack(ri).tolist(),
        )
        assert torch.equal(
            best.view(torch.int32), torch.stack(rb).view(torch.int32)
        ), "signed-zero values"
    print("PASS signed-zero radix selection and exact value bits", flush=True)


if __name__ == "__main__":
    main()
