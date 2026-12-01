"""A small DeepSeek-V3-style MoE in plain PyTorch (single GPU).

Default config matches the earlier torchtitan runs: 12 layers (1 dense + 11 MoE),
dim 512, MLA attention (kv_lora_rank 256, no q compression), 32 routed experts
(top-4, hidden 256) + 1 shared expert, sigmoid scores with normalized weights,
GPT-2 vocabulary. 209.5M total / 88.4M active parameters.

Expert selection uses scores + bias; the mixture weights use the unbiased scores,
so the bias (set by balance.py) only changes which experts are chosen.

Speed (follows torchtitan's local MoE path):
  - all experts in one grouped GEMM (torch._grouped_mm), no per-expert loop and no
    host sync; a per-expert loop is kept as the fallback and for testing
  - dispatch and combine are gathers by a permutation and its inverse, so neither
    direction needs a scatter-add
  - each Block is a pure function of its inputs (routing statistics are returned,
    not stored), so train.py can torch.compile it with fullgraph=True
  - MLA's value heads are zero-padded to the query/key head size so SDPA can use
    the flash kernel
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 50257
    seq_len: int = 2048
    dim: int = 512
    n_layers: int = 12
    n_dense_layers: int = 1
    n_heads: int = 8
    kv_lora_rank: int = 256
    qk_nope_dim: int = 64
    qk_rope_dim: int = 32
    v_dim: int = 64
    dense_hidden: int = 1536
    moe_hidden: int = 256
    num_experts: int = 32
    top_k: int = 4
    num_shared: int = 1
    rope_theta: float = 10000.0
    dense_ffn: bool = False  # control: every MoE layer becomes a dense SwiGLU with the same active size


def smoke_config(vocab_size: int, seq_len: int) -> Config:
    # Dims are multiples of 8 so the grouped GEMM's 16-byte stride rule holds in bf16.
    return Config(vocab_size=vocab_size, seq_len=seq_len, dim=64, n_layers=3, n_heads=2,
                  kv_lora_rank=32, qk_nope_dim=16, qk_rope_dim=8, v_dim=16,
                  dense_hidden=128, moe_hidden=32, num_experts=8, top_k=2)


def rope_cache(dim: int, seq_len: int, theta: float):
    inv = 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim)
    ang = torch.outer(torch.arange(seq_len).float(), inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    # x: [b, h, L, d]; rotate pairs (even, odd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2).type_as(x)


class MLA(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        qk = c.qk_nope_dim + c.qk_rope_dim
        self.wq = nn.Linear(c.dim, c.n_heads * qk, bias=False)
        self.wkv_a = nn.Linear(c.dim, c.kv_lora_rank + c.qk_rope_dim, bias=False)
        self.kv_norm = nn.RMSNorm(c.kv_lora_rank, eps=1e-6)
        self.wkv_b = nn.Linear(c.kv_lora_rank, c.n_heads * (c.qk_nope_dim + c.v_dim), bias=False)
        self.wo = nn.Linear(c.n_heads * c.v_dim, c.dim, bias=False)

    def forward(self, x, cos, sin):
        c, (b, L, _) = self.c, x.shape
        q = self.wq(x).view(b, L, c.n_heads, -1).transpose(1, 2)
        q_nope, q_rope = q.split([c.qk_nope_dim, c.qk_rope_dim], dim=-1)
        kv, k_rope = self.wkv_a(x).split([c.kv_lora_rank, c.qk_rope_dim], dim=-1)
        kv = self.wkv_b(self.kv_norm(kv)).view(b, L, c.n_heads, -1).transpose(1, 2)
        k_nope, v = kv.split([c.qk_nope_dim, c.v_dim], dim=-1)
        q_rope = apply_rope(q_rope, cos, sin)
        k_rope = apply_rope(k_rope.unsqueeze(1), cos, sin).expand(-1, c.n_heads, -1, -1)
        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)
        pad = q.shape[-1] - c.v_dim
        if pad > 0:  # flash attention needs one head size for q, k and v
            v = F.pad(v, (0, pad))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)[..., : c.v_dim]
        return self.wo(y.transpose(1, 2).reshape(b, L, -1))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _Gather(torch.autograd.Function):
    """out = x[src]; backward gathers by inv and sums the `fan` copies of each row.

    Used with src = perm // K (dispatch: each token appears K times) and with
    src = inv, fan = 1 (combine: a pure permutation). Both directions are gathers.
    """

    @staticmethod
    def forward(ctx, x, src, inv, fan):
        ctx.save_for_backward(inv)
        ctx.fan, ctx.n = fan, x.shape[0]
        return x[src]

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        g = g[inv]
        if ctx.fan > 1:
            g = g.view(ctx.n, ctx.fan, -1).sum(1)
        return g, None, None, None


def _grouped_mm_available() -> bool:
    return hasattr(torch, "_grouped_mm")


class MoE(nn.Module):
    """Routed experts + shared expert.

    forward returns (y, counts [E], margins [n, E] or None); balance.py turns the
    statistics of one optimizer step into the next step's bias.
    """

    use_grouped_mm = True  # set False to force the per-expert loop

    def __init__(self, c: Config):
        super().__init__()
        self.E, self.K, self.H = c.num_experts, c.top_k, c.moe_hidden
        self.router = nn.Linear(c.dim, c.num_experts, bias=False)
        self.register_buffer("bias", torch.zeros(c.num_experts), persistent=True)
        # Stored [E, out, in] like torchtitan; w13 fuses the gate (w1) and up (w3) projections.
        self.w13 = nn.Parameter(torch.empty(c.num_experts, 2 * c.moe_hidden, c.dim))
        self.w2 = nn.Parameter(torch.empty(c.num_experts, c.dim, c.moe_hidden))
        self.shared = SwiGLU(c.dim, c.moe_hidden * c.num_shared)
        self.collect_margins = False  # QB needs tau_t - s_{t,e}; set by balance.py

    def route(self, x):
        """Top-K experts by biased score; weights from the unbiased scores."""
        scores = torch.sigmoid(self.router(x).float())  # [n, E]
        k = self.K + 1 if self.collect_margins else self.K
        top_v, top_i = (scores + self.bias).topk(k, dim=-1)  # sorted, largest first
        idx = top_i[:, : self.K]
        margins = (top_v[:, self.K :] - scores).detach() if self.collect_margins else None
        w = scores.gather(-1, idx)
        return idx, w / w.sum(-1, keepdim=True), margins

    def _experts(self, xs, counts):
        """SwiGLU of each expert on its contiguous rows of xs (sorted by expert)."""
        if self.use_grouped_mm and _grouped_mm_available() and xs.is_cuda:
            offs = torch.cumsum(counts, 0, dtype=torch.int32)
            xs = xs.to(torch.bfloat16)
            h = torch._grouped_mm(xs, self.w13.to(torch.bfloat16).transpose(-2, -1), offs=offs)
            gate, up = h.chunk(2, dim=-1)
            return torch._grouped_mm(F.silu(gate) * up, self.w2.to(torch.bfloat16).transpose(-2, -1), offs=offs)
        out, start = [], 0
        for e, n in enumerate(counts.tolist()):  # fallback: one matmul per expert
            h = xs[start : start + n] @ self.w13[e].to(xs.dtype).t()
            gate, up = h.chunk(2, dim=-1)
            out.append((F.silu(gate) * up) @ self.w2[e].to(xs.dtype).t())
            start += n
        return torch.cat(out)

    def forward(self, x):
        b, L, d = x.shape
        flat = x.reshape(-1, d)
        n = flat.shape[0]
        idx, w, margins = self.route(flat)
        counts = torch.bincount(idx.flatten(), minlength=self.E)
        perm = torch.argsort(idx.flatten().to(torch.int32), stable=True)  # expert-major order
        inv = torch.empty_like(perm).scatter_(0, perm, torch.arange(perm.numel(), device=perm.device))
        xs = _Gather.apply(flat, perm // self.K, inv, self.K)  # [n*K, d]
        ys = self._experts(xs, counts)
        ys = _Gather.apply(ys, inv, perm, 1).view(n, self.K, d)  # back to token-major
        y = (ys.float() * w.unsqueeze(-1)).sum(1).to(flat.dtype)
        return (y + self.shared(flat)).view(b, L, d), counts, margins


class Block(nn.Module):
    def __init__(self, c: Config, moe: bool, hidden: int | None = None):
        super().__init__()
        self.attn_norm = nn.RMSNorm(c.dim, eps=1e-6)
        self.attn = MLA(c)
        self.ffn_norm = nn.RMSNorm(c.dim, eps=1e-6)
        self.ffn = MoE(c) if moe else SwiGLU(c.dim, hidden or c.dense_hidden)

    def forward(self, x, cos, sin):
        """Returns (x, counts, margins); counts and margins are None for a dense block."""
        x = x + self.attn(self.attn_norm(x), cos, sin)
        h = self.ffn(self.ffn_norm(x))
        if isinstance(h, tuple):
            h, counts, margins = h
            return x + h, counts, margins
        return x + h, None, None


class Transformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        # Dense control: an MoE layer's active FFN is (top_k + num_shared) experts of moe_hidden,
        # so the replacement SwiGLU has that hidden size and the active parameter count is unchanged.
        active_hidden = c.moe_hidden * (c.top_k + c.num_shared)
        self.layers = nn.ModuleList([
            Block(c, moe=False) if i < c.n_dense_layers
            else Block(c, moe=False, hidden=active_hidden) if c.dense_ffn
            else Block(c, moe=True)
            for i in range(c.n_layers)])
        self.norm = nn.RMSNorm(c.dim, eps=1e-6)
        self.head = nn.Linear(c.dim, c.vocab_size, bias=False)
        cos, sin = rope_cache(c.qk_rope_dim, c.seq_len, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.blocks = list(self.layers)  # what forward calls; train.py may swap in compiled blocks
        self._init()

    def _init(self):
        # std 0.02 everywhere; projections back into the residual stream scaled by depth.
        depth_scale = 1.0 / math.sqrt(2 * self.c.n_layers)
        for name, p in self.named_parameters():
            if p.dim() < 2:
                continue
            residual_out = name.endswith(("wo.weight", "w2.weight", "ffn.w2"))
            nn.init.normal_(p, std=0.02 * (depth_scale if residual_out else 1.0))

    def moe_layers(self):
        return [b.ffn for b in self.layers if isinstance(b.ffn, MoE)]

    def hidden(self, tokens):
        """Final normed hidden states [b, L, dim] and per-MoE-layer (counts, margins)."""
        L = tokens.shape[1]
        x = self.embed(tokens)
        cos, sin = self.cos[:L], self.sin[:L]
        stats = []
        for blk in self.blocks:
            x, counts, margins = blk(x, cos, sin)
            if counts is not None:
                stats.append((counts, margins))
        return self.norm(x), stats

    def forward(self, tokens):
        h, stats = self.hidden(tokens)
        return self.head(h), stats


def chunked_cross_entropy(h, head_weight, targets, chunk: int = 8192, ce_fn=None):
    """Mean CE of head(h) without keeping the full [tokens, vocab] logits.

    Each chunk's logits are recomputed in backward (activation checkpointing), so
    peak memory holds one chunk of logits instead of all of them.
    """
    from torch.utils.checkpoint import checkpoint

    ce_fn = ce_fn or _ce_sum
    h, targets = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        total = total + checkpoint(ce_fn, h[i : i + chunk], head_weight, targets[i : i + chunk],
                                   use_reentrant=False)
    return total / targets.numel()


def _ce_sum(h, w, y):
    return F.cross_entropy((h @ w.to(h.dtype).t()).float(), y, reduction="sum")


def count_params(model: Transformer):
    total = sum(p.numel() for p in model.parameters())
    c = model.c
    per_expert = 3 * c.dim * c.moe_hidden
    n_moe = len(model.moe_layers())  # 0 for the dense control: total == active
    active = total - n_moe * (c.num_experts - c.top_k) * per_expert
    return total, active
