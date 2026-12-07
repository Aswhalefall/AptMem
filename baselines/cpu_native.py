"""CPU audit only: execute exact native definitions without CUDA-initializing wan.__init__.

No changes to AST bodies, global modules, model files or torch.cuda. Attention
backend is explicitly CPU SDPA, so this audits semantics, not FlashAttention.
"""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import torch
from .kernels import sdpa

ROOT = Path(__file__).resolve().parents[1]


def definitions(path, names, namespace):
    tree = ast.parse((ROOT/path).read_text(), filename=str(ROOT/path))
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError('native source contract changed')
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ROOT/path), 'exec'), namespace)


def attention_module():
    ns = dict(torch=torch, nn=torch.nn, math=math, attention=sdpa)
    definitions('wan/modules/model.py', ['WanRMSNorm'], ns)
    definitions('wan/modules/model_fast.py', ['causal_rope_apply', 'CausalWanSelfAttention'], ns)
    return SimpleNamespace(**ns)


def camera_interpolator():
    import numpy as np
    from scipy.interpolate import interp1d
    from scipy.spatial.transform import Rotation, Slerp
    ns = dict(np=np, torch=torch, interp1d=interp1d, Rotation=Rotation, Slerp=Slerp)
    definitions('wan/utils/cam_utils.py', ['interpolate_camera_poses'], ns)
    return ns['interpolate_camera_poses']
