import math
import pytest
import torch
from aptmem.codec import PLRM
from aptmem.routing import Layout, View
from aptmem.readout import read_stats, merge, read
from aptmem.memory import Memory
from aptmem.checkpoint import load_config


def test_release_mask_and_mass():
    c = load_config()
    flat = [x for rank in c["mask"] for group in rank for x in group]
    assert [flat.count(m) for m in (1, 2, 3)] == [782, 800, 18]
    assert c["mass_schedule"] == [0.25, 1.0, 1.0, 1.0]


def test_partition_merge_matches_one_softmax():
    torch.manual_seed(13)
    q = torch.randn(1, 7, 3, 8)
    k = torch.randn(1, 21, 3, 8)
    v = torch.randn_like(k)
    pieces = [
        read_stats(q, k[:, :8], v[:, :8], math.log(4)),
        read_stats(q, k[:, 8:], v[:, 8:]),
    ]
    score = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(8)
    score[..., :8] += math.log(4)
    exact = torch.einsum("bhqk,bkhd->bqhd", score.softmax(-1), v)
    torch.testing.assert_close(merge(pieces).value, exact)


def test_p_and_op_are_different_measures():
    q = torch.zeros(1, 1, 1, 8)
    pair = lambda n, value: (
        torch.zeros(1, n, 1, 8),
        torch.full((1, n, 1, 8), float(value)),
    )
    current = pair(1, 2)
    empty = pair(0, 0)
    old = pair(4, 3)
    bank = pair(2, 10)
    # P bank mass 8 * .25 = 2, exact current mass 1.
    p = read(q, current, empty, empty, [(*bank, 8)], empty, 2, alpha=0.25)
    assert torch.allclose(p, torch.full_like(p, 22 / 3))
    # OP: O and P each receive half prior, then exact once: (2*3+4*10+1*2)/7.
    op = read(q, current, empty, old, [(*bank, 8)], empty, 3)
    assert torch.allclose(op, torch.full_like(op, 48 / 7))


def make_memory(modes, device="cpu"):
    layout = Layout(modes)
    models = {}
    for role in (2, 3):
        if layout.groups[role]:
            model = PLRM(10, 8, 128).to(device).eval().requires_grad_(False)
            models[role] = View(model, layout.groups[role])
    m = Memory(modes, models, "oldest", 10, layer=0, device=device)
    m.mass_schedule = [0.25, 1, 1, 1]
    m.phase = 0
    return m


@pytest.mark.parametrize(
    "modes", [[1] * 10, [2] * 10, [3] * 10, [1, 2, 3, 1, 2, 3, 1, 2, 1, 2]]
)
def test_clean_commit_prefix_mass_and_physical_backing(modes):
    torch.manual_seed(4)
    m = make_memory(modes)
    ft = 2
    if m.tree is not None:
        assert not m.tree.capture_match_records
    # Repeated first-frame descriptors must still form distinct real representatives.
    with torch.no_grad():
        for chunk in range(24):
            pre = torch.randn(1, 4 * ft, 10, 128)
            pre[:, :ft] = pre[:, :1].clone()
            post = torch.randn_like(pre)
            v = torch.randn_like(pre)
            q = torch.randn_like(pre)
            before = m.total
            for phase in range(4):
                m.phase = phase
                out = m.forward(q, pre, post, v, before, ft)
                assert torch.isfinite(out).all() and m.total == before
            m.forward(q, pre, post, v, before, ft, True)
            assert m.total == (chunk + 1) * 4 * ft and m.recent_k.shape[1] == 3 * ft
            if m.old_pos is not None:
                assert set(range(ft)).issubset(m.old_pos.tolist())
                assert m.old_k.shape[1] == len(m.old_pos)
                assert m.old_k.shape[2] == len(m.layout.old_heads)
                assert int(m.old_pos.max()) < m.total - 3 * ft
            for role, w in m.windows.items():
                assert m.anchors[role][0].shape[1] == min(m.expired, 13 * ft)
                assert sum(n for k, v, n in w.banks()) == max(0, m.expired - 13 * ft)
    with pytest.raises(ValueError):
        m.finalize_clean()
