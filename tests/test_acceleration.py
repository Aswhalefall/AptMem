"""Numerical gates for compact and batched memory execution."""

import pytest
import torch


def test_descriptor_argument_validates_shape():
    from aptmem.tree import GlobalLatentPrototypeTree
    from aptmem.config import OldestConfig

    tree = GlobalLatentPrototypeTree(OldestConfig())
    x = torch.zeros(1, 4, 10, 128)
    with pytest.raises(ValueError, match="descriptors"):
        tree.update_chunk(x, x, 0, descriptors=(torch.zeros(4, 1), torch.zeros(4, 2)))


def test_reference_preserves_logical_ranks():
    from types import SimpleNamespace
    from aptmem.integration import attached

    config = dict(
        mask=[[[1] * 10] * 40 for _ in range(4)], mass_schedule=[0.25, 1, 1, 1]
    )
    pipe = SimpleNamespace(
        infer_mode="causal_fast",
        sp_size=1,
        rank=0,
        model=SimpleNamespace(blocks=[None] * 40),
    )
    with attached(pipe, config, {(r, 0): {} for r in range(4)}):
        memory = pipe.kv_memory_options["factory"]("oldest", 40, layer=0, rank=0)
        assert [m.rank for m in memory.groups] == list(range(4))
    assert not hasattr(pipe, "kv_memory_options")


qualified_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="Requires the qualified SM100 architecture",
)


def groups(kind, cls):
    from aptmem.codec import PLRM
    from aptmem.routing import Layout, View

    layouts = {
        "o": [1] * 10,
        "p": [2] * 10,
        "op": [3] * 10,
        "mixed": [1, 2, 3, 1, 2, 3, 1, 2, 1, 2],
    }
    result = []
    for r in range(4):
        modes = layouts[
            (
                "p"
                if kind == "partial" and r == 0
                else "mixed" if kind == "partial" else kind
            )
        ]
        models = {}
        for role in (2, 3):
            ids = Layout(modes).groups[role]
            if ids:
                model = PLRM(10, 8, 128).cuda().eval().requires_grad_(False)
                models[role] = View(model, ids)
        m = cls(modes, models, "oldest", 10, layer=0, rank=r, device="cuda")
        m.mass_schedule = [0.25, 1, 1, 1]
        m.phase = 0
        result.append(m)
    return result


def equal(a, b, label):
    if isinstance(a, torch.Tensor):
        assert torch.equal(
            a, b
        ), f"{label}: max_abs={float((a.float()-b.float()).abs().max())}"
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), label
        for k in a:
            equal(a[k], b[k], f"{label}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), label
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, f"{label}.{i}")
    else:
        assert a == b, label


@qualified_gpu
@pytest.mark.parametrize("kind", ["o", "p", "op", "mixed", "partial"])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("ngroups", [1, 4])
def test_rollout_state_parity(kind, asynchronous, ngroups):
    from aptmem.memory import Memory
    from aptmem.integration import LayerMemory
    from aptmem.acceleration.runtime import CompactMemory, BatchedExecution
    from aptmem.acceleration.async_commit import CommitLane
    from aptmem.acceleration.batched_selector import FIELDS, COUNTERS

    torch.manual_seed(42)
    ref = LayerMemory(groups(kind, Memory)[:ngroups])
    torch.manual_seed(42)
    members = groups(kind, CompactMemory)[:ngroups]
    lane = CommitLane() if asynchronous else None
    opt = LayerMemory(members, execution=BatchedExecution(members, {}), lane=lane)
    gen = torch.Generator(device="cuda").manual_seed(137)
    previous = None
    ft = 8
    try:
        with torch.no_grad():
            for chunk in range(24):
                tensors = [
                    torch.randn(
                        (1, 4 * ft, 10 * ngroups, 128),
                        device="cuda",
                        dtype=torch.bfloat16,
                        generator=gen,
                    )
                    for _ in range(4)
                ]
                # Repeated descriptors exercise merges/collisions, not only node creation.
                if previous is not None and chunk % 3:
                    tensors[1] = previous[1].clone()
                    tensors[3] = previous[3].clone()
                tensors[1][:, :ft] = tensors[1][:, :1].clone()
                previous = tensors
                for phase in range(5):
                    ref.phase = opt.phase = min(phase, 3)
                    x = ref.forward(*tensors, chunk * 4 * ft, ft, phase == 4)
                    y = opt.forward(*tensors, chunk * 4 * ft, ft, phase == 4)
                    equal(x, y, f"{kind} chunk={chunk} phase={phase}")
                ref.finalize_clean()
                opt.finalize_clean()
                if lane:
                    lane.join(0)
                for r, (a, b) in enumerate(zip(ref.groups, opt.groups)):
                    for name in (
                        "total",
                        "expired",
                        "recent_k",
                        "recent_v",
                        "old_pos",
                        "old_k",
                        "old_v",
                        "anchors",
                    ):
                        equal(getattr(a, name), getattr(b, name), f"{r}.{name}")
                    for role in a.windows:
                        equal(
                            a.windows[role].state_dict(),
                            b.windows[role].state_dict(),
                            f"{r}.bank{role}",
                        )
                    if a.tree:
                        for field in (
                            *FIELDS,
                            *COUNTERS,
                            "processed_until",
                            "total_merged",
                            "total_opened",
                        ):
                            equal(
                                getattr(a.tree, field),
                                getattr(b.tree, field),
                                f"{r}.{field}",
                            )
                        assert set(range(ft)).issubset(b.old_pos.tolist())
    finally:
        if lane:
            lane.close()


@qualified_gpu
def test_production_shape_readout():
    from aptmem.readout import read as reference
    from aptmem.acceleration.readout import read

    gen = torch.Generator(device="cuda").manual_seed(900)
    with torch.no_grad():
        for heads in (1, 2, 10):

            def x(n):
                return torch.randn(
                    1, n, heads, 128, device="cuda", dtype=torch.bfloat16, generator=gen
                )

            q = x(6032)
            current = (x(6032), x(6032))
            recent = (x(64), x(64))
            anchor = (x(65), x(65))
            for n in (0, 1, 5, 8, 9):
                banks = [(x(256), x(256), float(257 + 37 * j)) for j in range(n)]
                for mode in (1, 2, 3):
                    for alpha in (0.25, 1.0):
                        old = (x(321), x(321)) if n else (x(0), x(0))
                        equal(
                            reference(
                                q,
                                current,
                                recent,
                                old,
                                banks,
                                anchor,
                                mode,
                                False,
                                alpha,
                            ),
                            read(
                                q,
                                current,
                                recent,
                                old,
                                banks,
                                anchor,
                                mode,
                                False,
                                alpha,
                            ),
                            f"read {heads,n,mode,alpha}",
                        )


@qualified_gpu
def test_descriptor_expiry_alignment():
    from aptmem.acceleration.runtime import eager_project, project
    from aptmem.tree import GlobalLatentPrototypeTree
    from aptmem.config import OldestConfig

    tree = GlobalLatentPrototypeTree(OldestConfig())
    with torch.no_grad():
        for ft in (8, 1508):
            previous = None
            for i in range(3):
                k, v = [
                    torch.randn(1, 4 * ft, 10, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)
                ]
                d = eager_project(tree, k, v, ft, i == 0)
                if previous is None:
                    equal(
                        tuple(x[:ft] for x in d),
                        project(tree, k[:, :ft], v[:, :ft]),
                        "first descriptor",
                    )
                else:
                    pk, pv, pd = previous
                    expected = project(
                        tree,
                        torch.cat((pk[:, ft:], k[:, :ft]), 1),
                        torch.cat((pv[:, ft:], v[:, :ft]), 1),
                    )
                    equal(
                        tuple(torch.cat((a[ft:], b[:ft]), 0) for a, b in zip(pd, d)),
                        expected,
                        "expiry descriptor",
                    )
                previous = k, v, d


@qualified_gpu
def test_packed_readers():
    from types import SimpleNamespace
    from aptmem.routing import Layout
    from aptmem.readout import read
    from aptmem.acceleration.anchor_parallel import AnchorRaggedO
    from aptmem.acceleration.anchor_packed import AnchorPackedP

    def x(n, h=10):
        return torch.randn(1, n, h, 128, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        q, post, value = x(6032, 40), x(6032, 40), x(6032, 40)
        for mode in (1, 2):
            members = []
            for r in range(4):
                banks = [(x(256), x(256), float(1509 + 77 * j)) for j in range(5)]
                members.append(
                    SimpleNamespace(
                        layout=Layout([mode] * 10),
                        recent_k=x(96),
                        recent_v=x(96),
                        old_k=x(4100 + r * 7),
                        old_v=x(4100 + r * 7),
                        anchor=(x(257), x(257)) if mode == 2 else (None, None),
                        windows={2: SimpleNamespace(banks=lambda b=banks: b)},
                    )
                )
            reader = AnchorRaggedO(members) if mode == 1 else AnchorPackedP(members, {})
            assert reader.supports(q)
            for alpha in (0.25, 1.0):
                out = []
                for r, m in enumerate(members):
                    sl = slice(10 * r, 10 * (r + 1))
                    empty = (post[:, :0, sl], value[:, :0, sl])
                    out.append(
                        read(
                            q[:, :, sl],
                            (post[:, :, sl], value[:, :, sl]),
                            (m.recent_k, m.recent_v),
                            (m.old_k, m.old_v),
                            m.windows[2].banks() if mode == 2 else [],
                            m.anchor if mode == 2 else empty,
                            mode,
                            False,
                            alpha,
                        )
                    )
                equal(
                    torch.cat(out, 2),
                    reader(q, post, value, alpha),
                    f"packed mode={mode} alpha={alpha}",
                )


@qualified_gpu
def test_rope_exact_and_fallback():
    from aptmem.acceleration.rope import CachedRoPE
    from wan.modules.model_fast import causal_rope_apply
    from wan.modules.model import rope_params

    freqs = torch.cat(
        [rope_params(1024, 44), rope_params(1024, 42), rope_params(1024, 42)], 1
    ).cuda()
    rope = CachedRoPE(causal_rope_apply)
    with torch.no_grad():
        for dtype in (torch.bfloat16, torch.float32):
            for grid in ((4, 2, 3), (4, 26, 58)):
                f, h, w = grid
                x = torch.randn(1, f * h * w, 40, 128, device="cuda", dtype=dtype)
                g = torch.tensor([grid])
                for start in (0, 4, 92):
                    equal(
                        causal_rope_apply(x, g, freqs, start),
                        rope(x, g, freqs, start),
                        "rope",
                    )
        x = torch.randn(1, 24, 40, 128, device="cuda", dtype=torch.bfloat16)[:, :, ::2]
        g = torch.tensor([[4, 2, 3]])
        equal(causal_rope_apply(x, g, freqs, 4), rope(x, g, freqs, 4), "fallback")
        assert rope.fallbacks > 0 and rope.calls > 0


@pytest.mark.parametrize(
    "name,expected",
    [
        ("reference", "reference"),
        ("accelerated", "accelerated"),
        ("accelerated-sync", "accelerated-sync"),
        ("b200", "accelerated"),
        ("b200-sync", "accelerated-sync"),
    ],
)
def test_runtime_names_and_legacy_cli(name, expected):
    from aptmem.generate import parser
    from aptmem.runtime import normalize_runtime

    assert normalize_runtime(name) == expected
    args = parser().parse_args(
        [
            "--checkpoint",
            "model",
            "--assets-dir",
            "assets",
            "--output",
            "output",
            "--runtime",
            name,
        ]
    )
    assert args.runtime == expected


@pytest.mark.parametrize("world,rank", [(1, 0), (4, 0), (4, 3)])
def test_reference_factory_uses_one_layer_implementation(world, rank):
    from types import SimpleNamespace
    from aptmem.integration import attached, LayerMemory

    pipe = SimpleNamespace(
        infer_mode="causal_fast",
        sp_size=world,
        rank=rank,
        model=SimpleNamespace(blocks=[None] * 40),
    )
    cfg = dict(mask=[[[1] * 10] * 40 for _ in range(4)], mass_schedule=[0.25, 1, 1, 1])
    with attached(pipe, cfg, {(r, 0): {} for r in range(4)}):
        layer = pipe.kv_memory_options["factory"]("oldest", 40 // world, layer=0)
        assert type(layer) is LayerMemory
        assert [m.rank for m in layer.groups] == (
            list(range(4)) if world == 1 else [rank]
        )
