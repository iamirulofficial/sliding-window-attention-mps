"""
Timed decode runners. This is the single place that guarantees an apples-to-apples
comparison between the cache policies: identical model, identical prefill, and an
identical teacher-forced token stream fed to both arms. The ONLY difference between
runs is the cache policy passed in.

Timing follows the plan's rules for Apple Silicon:
  - torch.inference_mode() everywhere (no autograd bookkeeping),
  - torch.mps.synchronize() bracketing every timed region (MPS dispatch is async),
  - per-config warmup discarded (lazy kernel compile / allocator growth),
  - two timing modes: per-token latency (sync each step -> the latency-vs-position
    curve) and bulk throughput (one sync at the end -> honest tokens/sec).
"""

import time

import torch

from .attention import Model


def device_of(name: str) -> torch.device:
    return torch.device(name)


def sync(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    # cpu: synchronous already


def make_token_stream(vocab_size: int, m: int, T: int, seed: int = 0):
    """Fixed prefix + generated token ids, identical across arms (teacher-forced)."""
    g = torch.Generator().manual_seed(seed)
    prefix = torch.randint(0, vocab_size, (m,), generator=g)
    gen = torch.randint(0, vocab_size, (T,), generator=g)
    return prefix, gen


@torch.inference_mode()
def per_token_latency(model: Model, policy, prefix, gen, m, n, device, warmup=32):
    """Sync each step -> per-position latency in ms. Returns (positions, latencies_ms)
    for steady-state steps (t >= warmup)."""
    cache = model.new_cache(policy, m, n, T_max=len(gen))
    prefix, gen = prefix.to(device), gen.to(device)
    model.prefill(prefix, cache)
    sync(device)
    positions, lat = [], []
    for t in range(len(gen)):
        tok = gen[t]
        sync(device)
        t0 = time.perf_counter()
        model.step(tok, cache, t)
        sync(device)
        dt = (time.perf_counter() - t0) * 1e3
        if t >= warmup:
            positions.append(t)
            lat.append(dt)
    return positions, lat


@torch.inference_mode()
def throughput_tps(model: Model, policy, prefix, gen, m, n, device, warmup_tokens=16):
    """One sync at the end -> tokens/sec for generating len(gen) tokens."""
    cache = model.new_cache(policy, m, n, T_max=len(gen))
    prefix, gen = prefix.to(device), gen.to(device)
    model.prefill(prefix, cache)
    # warm up a few steps so kernel compile / allocator growth isn't in the timed region
    for t in range(min(warmup_tokens, len(gen))):
        model.step(gen[t], cache, t)
    sync(device)
    # re-run a fresh generation for the clean timed measurement
    cache = model.new_cache(policy, m, n, T_max=len(gen))
    model.prefill(prefix, cache)
    sync(device)
    t0 = time.perf_counter()
    for t in range(len(gen)):
        model.step(gen[t], cache, t)
    sync(device)
    elapsed = time.perf_counter() - t0
    return len(gen) / elapsed


@torch.inference_mode()
def throughput_curve(model: Model, policy, prefix, gen, m, n, device, checkpoints, warmup_tokens=16):
    """Run one generation to len(gen); at each checkpoint T, sync and record the
    cumulative tokens/sec for producing the first T tokens. One run yields the whole
    TPS-vs-T curve (the paper's Table 4 semantics: overall TPS for output length T)."""
    prefix, gen = prefix.to(device), gen.to(device)
    # warm kernels on a throwaway cache so compile/alloc isn't timed
    warm = model.new_cache(policy, m, n, T_max=len(gen))
    model.prefill(prefix, warm)
    for t in range(min(warmup_tokens, len(gen))):
        model.step(gen[t], warm, t)
    sync(device)

    cache = model.new_cache(policy, m, n, T_max=len(gen))
    model.prefill(prefix, cache)
    sync(device)
    cps = set(checkpoints)
    out = {}
    t0 = time.perf_counter()
    for t in range(len(gen)):
        model.step(gen[t], cache, t)
        if (t + 1) in cps:
            sync(device)
            out[t + 1] = (t + 1) / (time.perf_counter() - t0)
    return out


@torch.inference_mode()
def empirical_cache_bytes(model: Model, policy, prefix, gen, m, n, checkpoints, device):
    """Sum element_size*nelement over the K/V the cache actually serves at each
    checkpoint -> the honest logical retained bytes. Used to validate the formula."""
    cache = model.new_cache(policy, m, n, T_max=len(gen))
    prefix, gen = prefix.to(device), gen.to(device)
    model.prefill(prefix, cache)
    out = {}
    cps = set(checkpoints)
    for t in range(len(gen)):
        model.step(gen[t], cache, t)
        n_stored = t + 1
        if n_stored in cps:
            b = 0
            for layer in range(model.cfg.n_layers):
                K, V = cache.view(layer, n_stored)
                b += K.element_size() * K.nelement() + V.element_size() * V.nelement()
            out[n_stored] = b
    return out


@torch.inference_mode()
def attn_only_latency(H, D, L, device, dtype, iters=50, warmup=20):
    """Time ONLY the decode attention op (q·Kᵀ, softmax, ·V) at cache length L.
    Isolates the O(L) attention cost from embeddings/MLP/sampling/interpreter."""
    scale = 1.0 / (D ** 0.5)
    q = torch.randn(H, 1, D, device=device, dtype=dtype)
    K = torch.randn(H, L, D, device=device, dtype=dtype)
    V = torch.randn(H, L, D, device=device, dtype=dtype)

    def one():
        s = torch.matmul(q, K.transpose(-1, -2)) * scale
        a = torch.softmax(s, dim=-1)
        return torch.matmul(a, V)

    for _ in range(warmup):
        one()
    sync(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        one()
        sync(device)
        times.append((time.perf_counter() - t0) * 1e3)
    return times
