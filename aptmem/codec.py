import torch
from torch import nn
from torch.nn import functional as F


class PLRM(nn.Module):
    """Recurrent synthetic post-RoPE K/V slots, shared across local heads."""

    def __init__(self, heads: int, slots: int = 256, dim: int = 128):
        super().__init__()
        self.heads, self.slots, self.dim = heads, slots, dim
        self.initial = nn.Parameter(torch.randn(heads, slots, dim) * 0.02)
        self.input = nn.Linear(2 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.write_logit = nn.Parameter(torch.tensor(-2.0))
        self.ffn_logit = nn.Parameter(torch.tensor(-2.0))

    def start(self):
        return self.initial

    def update(self, state, k_post, v):
        # Input [1,T,H,D]; independent attention per head.
        x = self.norm(
            self.input(torch.cat((k_post[0], v[0]), -1).transpose(0, 1).float())
        )
        q, k, value = self.q(state), self.k(x), self.v(x)
        change = F.scaled_dot_product_attention(
            q[:, None], k[:, None], value[:, None], dropout_p=0
        )[:, 0]
        state = state + self.write_logit.sigmoid() * self.out(change)
        return state + self.ffn_logit.sigmoid() * self.ffn(state)

    def decode(self, state, dtype):
        x = self.norm(state)
        return self.to_k(x).permute(1, 0, 2)[None].to(dtype), self.to_v(x).permute(
            1, 0, 2
        )[None].to(dtype)
