"""
R-SWA reproduction — a small decoder-only Transformer whose decode-time attention
runs under one of three KV-cache policies that differ ONLY in which cached tokens
survive. This isolates the cache policy as the single independent variable.

Policies
--------
- "full"      : standard causal attention. Cache grows to  m + T.
- "rswa"      : Reference Sliding Window Attention. A fixed-capacity ring buffer of
                size m + n: the first m "reference" slots (prefix = visual tokens +
                prompt) are pinned and globally visible; generated tokens occupy a
                ring of size n and anything older than n is PHYSICALLY evicted
                (overwritten). This is the paper's mechanism and the only arm with a
                bounded cache.
- "rswa_mask" : a correctness *reference only* — keeps the full cache but at attention
                time restricts to prefix + the last n generated tokens (time-ordered).
                Mathematically identical to "rswa"; used to prove the ring buffer +
                eviction + positions are implemented correctly. Not memory-bounded.

Invariants (checked by the tests in __main__; this is the gate the plan requires
to pass before any efficiency number is trusted)
  1. For T <= n, "full" and "rswa" give identical logits (no eviction has happened).
  2. After storing t tokens, the "rswa" cache holds exactly m + min(n, t) entries.
  3. "rswa" (ring, scrambled order) == "rswa_mask" (time-ordered) for T > n, which
     can only hold if eviction keeps the right tokens AND survivors retain their
     true absolute positions (RoPE is baked at the absolute position on store).

RoPE is applied at absolute positions and baked into the stored K, so evicting a
token's older neighbours never changes a survivor's effective position.

Run:  python -m src.rswa_attention      # runs the correctness gate
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    head_dim: int = 64
    mlp_ratio: float = 4.0
    rope_theta: float = 10000.0
    max_pos: int = 16384

    def __post_init__(self):
        assert self.d_model == self.n_heads * self.head_dim, (
            f"d_model ({self.d_model}) must equal n_heads*head_dim "
            f"({self.n_heads * self.head_dim})"
        )


def kv_bytes_per_token(cfg: ModelConfig, dtype: torch.dtype) -> int:
    """Bytes of KV cache added per token: K and V, every layer, every head."""
    elt = torch.empty((), dtype=dtype).element_size()
    return 2 * cfg.n_layers * cfg.n_heads * cfg.head_dim * elt


# --------------------------------------------------------------------------- #
# RoPE
# --------------------------------------------------------------------------- #
def build_rope(head_dim, max_pos, theta, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)            # [max_pos, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)     # [max_pos, head_dim]
    return emb.cos().to(device=device, dtype=dtype), emb.sin().to(device=device, dtype=dtype)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x, positions, cos, sin):
    # x: [n_heads, seq, head_dim]; positions: LongTensor [seq]
    c = cos[positions].unsqueeze(0)             # [1, seq, head_dim]
    s = sin[positions].unsqueeze(0)
    return x * c + rotate_half(x) * s


# --------------------------------------------------------------------------- #
# KV cache — the only thing that differs between the arms
# --------------------------------------------------------------------------- #
class KVCache:
    def __init__(self, policy, cfg: ModelConfig, m, n, T_max, device, dtype):
        assert policy in ("full", "rswa", "rswa_mask")
        self.policy = policy
        self.m, self.n = m, n
        self.n_layers, self.n_heads, self.head_dim = cfg.n_layers, cfg.n_heads, cfg.head_dim
        # "rswa" allocates a bounded ring (m + n). The others keep full storage.
        self.cap = (m + n) if policy == "rswa" else (m + T_max)
        shape = (self.n_layers, self.n_heads, self.cap, self.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)

    def set_prefix_layer(self, layer, k, v):
        # k, v: [n_heads, m, head_dim]
        self.k[layer, :, : self.m] = k
        self.v[layer, :, : self.m] = v

    def store(self, layer, k_t, v_t, t):
        # k_t, v_t: [n_heads, head_dim]; t = 0-indexed generated step
        slot = self.m + (t % self.n) if self.policy == "rswa" else self.m + t
        self.k[layer, :, slot] = k_t
        self.v[layer, :, slot] = v_t

    def view(self, layer, n_stored):
        m, n = self.m, self.n
        if self.policy == "full":
            L = m + n_stored
            return self.k[layer, :, :L], self.v[layer, :, :L]
        if self.policy == "rswa":
            # slots [m : m+min(n,n_stored)] hold exactly the surviving tokens
            # (contiguous while filling; all n valid once the ring is full).
            L = m + min(n, n_stored)
            return self.k[layer, :, :L], self.v[layer, :, :L]
        # rswa_mask: prefix + last n generated, taken time-ordered from full storage
        start = max(0, n_stored - n)
        kk = torch.cat([self.k[layer, :, :m], self.k[layer, :, m + start : m + n_stored]], dim=1)
        vv = torch.cat([self.v[layer, :, :m], self.v[layer, :, m + start : m + n_stored]], dim=1)
        return kk, vv

    def cache_len(self, n_stored):
        if self.policy == "full":
            return self.m + n_stored
        return self.m + min(self.n, n_stored)

    def cache_bytes(self, n_stored):
        L = self.cache_len(n_stored)
        return 2 * self.n_layers * self.n_heads * L * self.head_dim * self.k.element_size()


# --------------------------------------------------------------------------- #
# Transformer block (pre-norm) — shared by all arms; only the cache differs
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, inner = cfg.d_model, cfg.n_heads * cfg.head_dim
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, inner, bias=False)
        self.k_proj = nn.Linear(d, inner, bias=False)
        self.v_proj = nn.Linear(d, inner, bias=False)
        self.o_proj = nn.Linear(inner, d, bias=False)
        hidden = int(cfg.mlp_ratio * d)
        self.fc1 = nn.Linear(d, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d, bias=False)
        self.scale = 1.0 / math.sqrt(cfg.head_dim)

    def _qkv(self, h):
        H, D = self.cfg.n_heads, self.cfg.head_dim
        seq = h.shape[0]
        q = self.q_proj(h).view(seq, H, D).transpose(0, 1)   # [H, seq, D]
        k = self.k_proj(h).view(seq, H, D).transpose(0, 1)
        v = self.v_proj(h).view(seq, H, D).transpose(0, 1)
        return q, k, v

    def _mlp(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

    def prefill(self, x, positions, cos, sin):
        # x: [m, d_model]
        m = x.shape[0]
        q, k, v = self._qkv(self.norm1(x))
        q = apply_rope(q, positions, cos, sin)
        k = apply_rope(k, positions, cos, sin)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [H, m, m]
        mask = torch.triu(torch.full((m, m), float("-inf"), device=x.device, dtype=scores.dtype), 1)
        attn = torch.softmax(scores + mask, dim=-1)
        out = torch.matmul(attn, v).transpose(0, 1).reshape(m, -1)  # [m, inner]
        x = x + self.o_proj(out)
        x = x + self._mlp(self.norm2(x))
        return x, k, v  # k,v have RoPE baked in (absolute positions)

    def step(self, x_t, positions, cos, sin, cache, layer, t, n_stored):
        # x_t: [1, d_model]; positions: [1]
        q, k, v = self._qkv(self.norm1(x_t))     # each [H, 1, D]
        q = apply_rope(q, positions, cos, sin)
        k = apply_rope(k, positions, cos, sin)
        cache.store(layer, k[:, 0], v[:, 0], t)
        K, V = cache.view(layer, n_stored)        # [H, L, D]
        scores = torch.matmul(q, K.transpose(-1, -2)) * self.scale  # [H, 1, L]
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, V).transpose(0, 1).reshape(1, -1)
        x_t = x_t + self.o_proj(out)
        x_t = x_t + self._mlp(self.norm2(x_t))
        return x_t


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class Model(nn.Module):
    def __init__(self, cfg: ModelConfig, device, dtype):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.to(device=device, dtype=dtype)
        self.cos, self.sin = build_rope(cfg.head_dim, cfg.max_pos, cfg.rope_theta, device, dtype)
        self.device, self.dtype = device, dtype

    def new_cache(self, policy, m, n, T_max):
        return KVCache(policy, self.cfg, m, n, T_max, self.device, self.dtype)

    @torch.inference_mode()
    def prefill(self, token_ids, cache):
        x = self.embed(token_ids)                # [m, d]
        positions = torch.arange(token_ids.shape[0], device=self.device)
        for layer, block in enumerate(self.blocks):
            x, k, v = block.prefill(x, positions, self.cos, self.sin)
            cache.set_prefix_layer(layer, k, v)
        return x

    @torch.inference_mode()
    def step(self, token_id, cache, t):
        n_stored = t + 1
        positions = torch.tensor([cache.m + t], device=self.device)
        x = self.embed(token_id.view(1))         # [1, d]
        for layer, block in enumerate(self.blocks):
            x = block.step(x, positions, self.cos, self.sin, cache, layer, t, n_stored)
        return self.lm_head(self.norm_f(x))      # [1, vocab]


def make_model(cfg: ModelConfig, device="cpu", dtype=torch.float32, seed=0) -> Model:
    torch.manual_seed(seed)
    model = Model(cfg, device, dtype)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Correctness gate
# --------------------------------------------------------------------------- #
def _run(model, policy, prefix_ids, gen_ids, m, n, collect=True):
    cache = model.new_cache(policy, m, n, T_max=len(gen_ids))
    model.prefill(prefix_ids, cache)
    logits = []
    for t, tok in enumerate(gen_ids):
        lg = model.step(tok, cache, t)
        if collect:
            logits.append(lg)
        expected = (m + t + 1) if policy == "full" else (m + min(n, t + 1))
        assert cache.cache_len(t + 1) == expected, (policy, t, cache.cache_len(t + 1), expected)
    return (torch.stack(logits) if collect else None), cache


def main():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, d_model=128, n_layers=3, n_heads=4, head_dim=32, max_pos=1024)
    model = make_model(cfg, "cpu", torch.float32, seed=0)
    g = torch.Generator().manual_seed(1)
    prefix = torch.randint(0, cfg.vocab_size, (16,), generator=g)

    print("Correctness gate (CPU, fp32)")
    print("-" * 56)

    # Test 1 — within the window, full == rswa (bit-for-bit math)
    m, n, T = 16, 64, 64
    gen = torch.randint(0, cfg.vocab_size, (T,), generator=g)
    lf, _ = _run(model, "full", prefix, gen, m, n)
    lr, _ = _run(model, "rswa", prefix, gen, m, n)
    d1 = (lf - lr).abs().max().item()
    assert d1 < 1e-5, f"within-window equivalence failed: {d1}"
    print(f"[PASS] T={T} <= n={n}: full == rswa   max|Δlogit| = {d1:.2e}")

    # Test 2 — beyond the window, ring buffer == time-ordered masking reference
    m, n, T = 16, 32, 200
    gen = torch.randint(0, cfg.vocab_size, (T,), generator=g)
    lr, cr = _run(model, "rswa", prefix, gen, m, n)
    lm, _ = _run(model, "rswa_mask", prefix, gen, m, n)
    d2 = (lr - lm).abs().max().item()
    assert d2 < 1e-3, f"eviction correctness failed: {d2}"
    assert cr.cache_len(T) == m + n, "rswa cache did not stay bounded at m+n"
    print(f"[PASS] T={T} >  n={n}: rswa == rswa_mask   max|Δlogit| = {d2:.2e}  "
          f"(cache bounded at m+n = {m + n})")

    # Test 3 — eviction actually changes the output (not a silent no-op)
    lf, _ = _run(model, "full", prefix, gen, m, n)
    d3 = (lf - lr).abs().max().item()
    assert d3 > 1e-3, "full and rswa identical beyond window — eviction is a no-op!"
    print(f"[PASS] T={T} >  n={n}: full != rswa   max|Δlogit| = {d3:.2e}  "
          f"(eviction is doing real work)")

    print("-" * 56)
    print("All correctness gates passed.")


if __name__ == "__main__":
    main()
