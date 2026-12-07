import ast
import math
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from baselines.sources import verify


def freqs(dim=12, length=512):
    c = dim//2
    parts = (c-2*(c//3), c//3, c//3)
    return torch.cat([torch.polar(torch.ones(length, n, dtype=torch.float64),
                     torch.arange(length, dtype=torch.float64)[:, None]
                     * 10000**(-torch.arange(n, dtype=torch.float64)/n)) for n in parts], 1)


def batch(seed=7, ft=4, cf=3, heads=2, dim=12):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(1, ft*cf, heads, dim, generator=g) for _ in range(4))


def extract(repo, relative, names, cls=None, extra=None):
    """Execute only named AST definitions from HASH-VERIFIED official source.

    Avoids importing upstream WAN, CUDA compilation, checkpoint loaders, or setup.py.
    """
    from baselines.sources import ROOT
    if not (ROOT / "upstream" / repo).exists():
        import pytest
        pytest.skip("Optional upstream audit: run python -m baselines.sources --fetch")
    path = verify(repo)/relative
    tree = ast.parse(path.read_text())
    body = tree.body if cls is None else next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    nodes = [n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if len(nodes) != len(names):
        raise ValueError('missing upstream definition')
    namespace = dict(torch=torch, F=F, math=math)
    namespace.update(extra or {})
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), namespace)
    return SimpleNamespace(**namespace)
