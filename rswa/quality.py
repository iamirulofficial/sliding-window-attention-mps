"""
Part B — quality stress test. Tries to break the paper's "no quality loss" claim.

R-SWA evicts generated tokens older than n. That MUST lose information; the question
is when it matters. Hypothesis:
  - H3: if the needed token is in the always-visible reference region (prefix), recall
        stays high for every window n  (this is the OCR case: the source is always in view).
  - H4: if the needed token is in the generated stream at distance d behind the query,
        recall holds while d < n and falls off a cliff once d > n (it has been evicted).

We measure this on a real pretrained LM with an associative-recall (induction) probe.
Because R-SWA's *output* is identical whether we physically evict or just mask (proven
in Part A: rswa == rswa_mask), we implement the window here as a custom attention MASK
and read the next-token logits from a single forward pass — robust and fast. The
memory/latency win is established separately in Part A; here we only care about quality.

Run:  python -m src.quality_hf --model Qwen/Qwen2.5-0.5B --device mps
"""

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")
RAW = os.path.join(RESULTS, "raw")
FIGS = os.path.join(RESULTS, "figures")
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

PASSAGE = (
    "The history of computation is a history of managing memory. Early machines stored "
    "their state on spinning drums and mercury delay lines, and every design since has "
    "wrestled with the same tension between how much a system can remember and how fast "
    "it can act on what it remembers. Attention mechanisms in modern language models make "
    "this tension concrete: each new token can in principle consult every token that came "
    "before it, which is powerful but expensive, because the cost of looking back grows "
    "with the length of the conversation. A sliding window changes the bargain. Instead of "
    "remembering everything, the model keeps a fixed budget of recent context and a pinned "
    "set of reference material that never expires. For tasks where the answer is always "
    "visible in that reference set, the trade costs nothing. For tasks where the thread of "
    "reasoning stretches back beyond the window, something is quietly lost, and the model "
    "behaves as though the older part of the conversation never happened at all."
)


def build_rswa_mask(S, m, n, device, dtype):
    """Additive 4D mask [1,1,S,S]: position i attends to prefix [0,m) and the window
    [i-n+1, i] (causal). n=None -> full causal."""
    i = torch.arange(S, device=device).view(S, 1)
    j = torch.arange(S, device=device).view(1, S)
    causal = j <= i
    if n is None:
        allowed = causal
    else:
        allowed = causal & ((j < m) | (j >= i - n + 1))
    mask = torch.zeros(S, S, device=device, dtype=dtype)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask.view(1, 1, S, S)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


# --------------------------------------------------------------------------- #
# associative-recall probe (token-level induction; content-agnostic)
# --------------------------------------------------------------------------- #
def build_recall_batch(B, m, S, region, d, lo, hi, rng, key_len=8):
    """B sequences of length S. The query is a unique KEY sequence of `key_len` random
    tokens repeated at the very end; the model should predict the VALUE token that
    followed that key earlier. Induction heads copy on a multi-token match — a single
    token is too weak (verified: lone-token recall ≈ 0 even under full attention).

    The key→value binding is planted either in the prefix [0,m) (always visible) or in
    the stream with its value at distance d behind the query. Everything else is random
    distractor tokens; an 8-gram collision is astronomically unlikely, so no scrubbing."""
    ids = rng.integers(lo, hi, size=(B, S))
    val = rng.integers(lo, hi, size=B)
    keys = rng.integers(lo, hi, size=(B, key_len))
    q = S - 1
    for b in range(B):
        vpos = rng.integers(key_len, m) if region == "prefix" else q - d
        ids[b, vpos - key_len: vpos] = keys[b]      # planted key sequence
        ids[b, vpos] = val[b]                        # planted value (follows the key)
        ids[b, q - key_len + 1: q + 1] = keys[b]     # query = same key at the end
    return torch.from_numpy(ids).long(), torch.from_numpy(val).long(), q


@torch.inference_mode()
def recall_accuracy(model, ids, v_needle, query_pos, m, n, device, dtype):
    S = ids.shape[1]
    mask = build_rswa_mask(S, m, n, device, dtype)
    # query_pos is the last token; compute logits for that position only. Materializing
    # logits for all B*S positions over a 150k vocab overflows the MPS matmul kernel limit.
    out = model(input_ids=ids.to(device), attention_mask=mask, logits_to_keep=1)
    logits = out.logits[:, -1, :].float().cpu()   # [B, vocab]
    pred = logits.argmax(-1)
    correct = (pred == v_needle).numpy()
    # soft signal: probability mass on the correct value token
    probs = torch.softmax(logits, dim=-1)
    pcorrect = probs[torch.arange(len(v_needle)), v_needle].numpy()
    return correct, pcorrect


# --------------------------------------------------------------------------- #
# perplexity under windowing
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def perplexity(model, ids, m, n, device, dtype):
    S = ids.shape[1]
    mask = build_rswa_mask(S, m, n, device, dtype)
    out = model(input_ids=ids.to(device), attention_mask=mask)
    logits = out.logits[0, :-1, :].float()
    targets = ids[0, 1:].to(logits.device)
    nll = torch.nn.functional.cross_entropy(logits[m:], targets[m:])  # score the stream only
    return float(torch.exp(nll))


# --------------------------------------------------------------------------- #
def run(args):
    os.makedirs(RAW, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    print(f"Loading {args.model} ({args.dtype}) on {args.device} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="eager")
    model.to(device).eval()
    vocab = model.config.vocab_size
    lo, hi = 1000, vocab - 1000
    rng = np.random.default_rng(0)
    n_values = [32, 64, 128, 256]
    d_values = [16, 32, 64, 128, 256, 512]
    m = args.m
    S = m + max(d_values) + 16
    B = args.trials
    short = args.model.split("/")[-1]

    rows = []

    # ---- positive control: full attention must recall (else task too hard) ----
    ids, vn, qpos = build_recall_batch(B, m, S, "stream", max(d_values), lo, hi, rng)
    ctrl, _ = recall_accuracy(model, ids, vn, qpos, m, None, device, dtype)
    print(f"positive control (full attention, d={max(d_values)}): "
          f"recall = {ctrl.mean():.2f}  (needs to be high for the probe to be valid)")

    # ---- H4: stream needle, accuracy over (d x n) ----
    print("stream-needle sweep (d x n) ...")
    heat = np.zeros((len(d_values), len(n_values)))
    heat_full = np.zeros(len(d_values))
    for di, d in enumerate(d_values):
        ids, vn, qpos = build_recall_batch(B, m, S, "stream", d, lo, hi, rng)
        cf, _ = recall_accuracy(model, ids, vn, qpos, m, None, device, dtype)
        heat_full[di] = cf.mean()
        for ni, n in enumerate(n_values):
            c, pc = recall_accuracy(model, ids, vn, qpos, m, n, device, dtype)
            acc = float(c.mean())
            heat[di, ni] = acc
            lo_ci, hi_ci = wilson(int(c.sum()), len(c))
            rows.append(dict(metric="recall_acc", region="stream", d=d, n=n, model=short,
                             value=acc, ci_lo=lo_ci, ci_hi=hi_ci, trials=len(c)))
        print(f"  d={d:4d}: full={heat_full[di]:.2f}  " +
              "  ".join(f"n{n}={heat[di, ni]:.2f}" for ni, n in enumerate(n_values)))

    # ---- H3: prefix needle, accuracy vs n (should stay high) ----
    print("prefix-needle sweep (vs n) ...")
    prefix_acc = {}
    for n in n_values + [None]:
        ids, vn, qpos = build_recall_batch(B, m, S, "prefix", 0, lo, hi, rng)
        c, _ = recall_accuracy(model, ids, vn, qpos, m, n, device, dtype)
        key = "full" if n is None else n
        prefix_acc[key] = float(c.mean())
        lo_ci, hi_ci = wilson(int(c.sum()), len(c))
        rows.append(dict(metric="recall_acc", region="prefix", d=-1,
                         n=(-1 if n is None else n), model=short,
                         value=float(c.mean()), ci_lo=lo_ci, ci_hi=hi_ci, trials=len(c)))
    print("  prefix recall:", {k: round(v, 2) for k, v in prefix_acc.items()})

    # ---- H-extra: perplexity vs n ----
    print("perplexity vs n ...")
    enc = tok(PASSAGE, return_tensors="pt").input_ids
    ppl = {}
    for n in n_values + [None]:
        key = "full" if n is None else n
        ppl[key] = perplexity(model, enc, m=min(m, enc.shape[1] // 4), n=n, device=device, dtype=dtype)
        rows.append(dict(metric="perplexity", region="text", d=-1,
                         n=(-1 if n is None else n), model=short,
                         value=ppl[key], ci_lo=ppl[key], ci_hi=ppl[key], trials=1))
    print("  perplexity:", {k: round(v, 2) for k, v in ppl.items()})

    # ---- save ----
    np.savez(os.path.join(RAW, f"quality_{short}.npz"),
             heat=heat, heat_full=heat_full, d_values=np.array(d_values),
             n_values=np.array(n_values),
             prefix_acc=np.array([prefix_acc[k] for k in n_values + ["full"]]),
             ppl=np.array([ppl[k] for k in n_values + ["full"]]),
             control=float(ctrl.mean()))
    df = pd.DataFrame(rows)
    csv = os.path.join(RESULTS, "summary.csv")
    df.to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)

    make_quality_figures(short, d_values, n_values, heat, heat_full, prefix_acc, ppl)
    print("saved quality raw, summary rows, and figures.")


def make_quality_figures(short, d_values, n_values, heat, heat_full, prefix_acc, ppl):
    # fig6 — recall: heatmap (stream) + prefix line
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    im = ax1.imshow(heat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, origin="lower")
    ax1.set_xticks(range(len(n_values))); ax1.set_xticklabels([f"n={n}" for n in n_values])
    ax1.set_yticks(range(len(d_values))); ax1.set_yticklabels([f"d={d}" for d in d_values])
    ax1.set_xlabel("R-SWA window n"); ax1.set_ylabel("needle distance d (in the stream)")
    ax1.set_title("Recall when the needle is in the generated stream\n(cliff expected at d ≈ n)")
    for di in range(len(d_values)):
        for ni in range(len(n_values)):
            ax1.text(ni, di, f"{heat[di, ni]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax1, label="recall accuracy")

    ax2.plot(n_values, [prefix_acc[n] for n in n_values], "o-", color="#27ae60",
             label="needle in prefix")
    ax2.plot(n_values, [heat[di_max_d(d_values), ni] for ni in range(len(n_values))],
             "s--", color="#c0392b", label=f"needle in stream (d={d_values[-1]})")
    ax2.axhline(prefix_acc["full"], ls=":", color="gray", label="full attention")
    ax2.set_xlabel("R-SWA window n"); ax2.set_ylabel("recall accuracy"); ax2.set_ylim(-0.05, 1.05)
    ax2.set_title("Reference region stays recallable;\nstream beyond the window does not")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, f"fig6_recall_{short}.png"), dpi=130); plt.close()

    # fig7 — perplexity vs n
    keys = n_values + ["full"]
    xs = list(range(len(keys)))
    plt.figure(figsize=(7, 4.5))
    plt.plot(xs, [ppl[k] for k in keys], "o-", color="#8e44ad")
    plt.xticks(xs, [f"n={k}" if k != "full" else "full" for k in keys])
    plt.xlabel("R-SWA window n"); plt.ylabel("perplexity on held-out text (stream)")
    plt.title(f"Language-modeling perplexity vs window size [{short}]")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(FIGS, f"fig7_perplexity_{short}.png"), dpi=130); plt.close()


def di_max_d(d_values):
    return len(d_values) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--dtype", default="fp32", choices=list(DTYPES))
    ap.add_argument("--trials", type=int, default=64)
    ap.add_argument("--m", type=int, default=64)
    args = ap.parse_args()
    torch.manual_seed(0)
    run(args)


if __name__ == "__main__":
    main()
