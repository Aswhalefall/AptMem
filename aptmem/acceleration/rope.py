"""FP64 RoPE rotation with one shared phase table; native fallback for other shapes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    X,
    PHASE,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pair < N * H * C
    phase = pair // (H * C) * C + pair % C
    a = tl.load(X + 2 * pair, valid, 0).to(tl.float64)
    b = tl.load(X + 2 * pair + 1, valid, 0).to(tl.float64)
    c = tl.load(PHASE + 2 * phase, valid, 0)
    d = tl.load(PHASE + 2 * phase + 1, valid, 0)
    tl.store(OUT + 2 * pair, (a * c - b * d).to(tl.float32), valid)
    tl.store(OUT + 2 * pair + 1, (a * d + b * c).to(tl.float32), valid)


class CachedRoPE:
    def __init__(self, native):
        self.native = native
        self.last = self.phase = self.owner = None
        self.calls = self.builds = self.fallbacks = 0

    def __call__(self, x, grid_sizes, freqs, start_frame=0):
        if (
            torch.is_grad_enabled()
            or x.shape[0] != 1
            or not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float32)
            or not x.is_contiguous()
            or freqs.dtype != torch.complex128
            or grid_sizes.device.type != "cpu"
        ):
            self.fallbacks += 1
            return self.native(x, grid_sizes, freqs, start_frame)
        f, h, w = grid_sizes.tolist()[0]
        n, heads, d = x.shape[1:]
        if n != f * h * w or d != 128:
            self.fallbacks += 1
            return self.native(x, grid_sizes, freqs, start_frame)
        key = (start_frame, f, h, w)
        if self.last != key or self.owner is not freqs:
            t, y, z = freqs.split((22, 21, 21), 1)
            self.phase = torch.cat(
                (
                    t[start_frame : start_frame + f, None, None].expand(f, h, w, 22),
                    y[None, :h, None].expand(f, h, w, 21),
                    z[None, None, :w].expand(f, h, w, 21),
                ),
                -1,
            ).reshape(n, 1, 64)
            self.last, self.owner = key, freqs
            self.builds += 1
        self.calls += 1
        out = torch.empty_like(x)
        _rotate[(triton.cdiv(n * heads * 64, 256),)](
            x,
            torch.view_as_real(self.phase),
            out,
            n,
            heads,
            64,
            256,
            enable_fp_fusion=False,
        )
        return out
