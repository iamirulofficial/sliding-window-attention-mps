"""
Part A — efficiency sweeps. Reproduces the paper's two efficiency claims on a
generic small Transformer:
  - KV-cache memory: bounded (m+n) for R-SWA vs linear (m+T) for full attention.
  - Decode latency / throughput: flat for R-SWA vs growing/declining for full.

Outputs (under results/):
  raw/efficiency_<device>_<dtype>.npz   raw arrays for re-analysis
  figures/fig1_memory.png               cache bytes vs T  (analytical + empirical markers)
  figures/fig2_latency_vs_position.png  per-token latency vs position (full vs R-SWA)
  figures/fig3_throughput_vs_T.png      tokens/sec vs T, with the n-ablation
  figures/fig4_attn_only.png            attention-only latency vs cache length
  summary.csv                           headline numbers (appended)

Run:  python -m src.bench_efficiency --device mps --dtype bf16
      python -m src.bench_efficiency --device cpu --dtype fp32 --tmax 4096 --reps 3
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .attention import ModelConfig, make_model, kv_bytes_per_token
from . import decode_loop as dl

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")
RAW = os.path.join(RESULTS, "raw")
FIGS = os.path.join(RESULTS, "figures")

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


# --------------------------------------------------------------------------- #
# stats helpers
# --------------------------------------------------------------------------- #
def robust(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(
        median=float(np.median(x)),
        iqr=float(np.percentile(x, 75) - np.percentile(x, 25)),
        p25=float(np.percentile(x, 25)),
        p75=float(np.percentile(x, 75)),
        trimmed_mean=float(stats_trim_mean(x, 0.1)),
        n=int(x.size),
    )


def stats_trim_mean(x, prop):
    x = np.sort(np.asarray(x, dtype=np.float64))
    k = int(len(x) * prop)
    return float(np.mean(x[k: len(x) - k])) if len(x) - 2 * k > 0 else float(np.mean(x))


def bin_curve(positions, values, n_bins=40):
    """Median value per position-bin -> a clean curve from noisy per-step samples."""
    positions = np.asarray(positions)
    values = np.asarray(values)
    edges = np.linspace(positions.min(), positions.max() + 1, n_bins + 1)
    idx = np.digitize(positions, edges) - 1
    xs, med, lo, hi = [], [], [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() == 0:
            continue
        xs.append(float(positions[sel].mean()))
        v = values[sel]
        med.append(float(np.median(v)))
        lo.append(float(np.percentile(v, 25)))
        hi.append(float(np.percentile(v, 75)))
    return np.array(xs), np.array(med), np.array(lo), np.array(hi)


# --------------------------------------------------------------------------- #
# main sweep
# --------------------------------------------------------------------------- #
def run(args):
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    device = dl.device_of(args.device)
    dtype = DTYPES[args.dtype]
    if device.type == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    tag = f"{args.device}_{args.dtype}"

    m = args.m
    Tmax = args.tmax
    n_values = [32, 64, 128, 256]
    T_checkpoints = [t for t in [256, 512, 1024, 2048, 4096, 8192] if t <= Tmax]

    cfg = ModelConfig(vocab_size=4096, d_model=768, n_layers=12, n_heads=12,
                      head_dim=64, mlp_ratio=4.0, max_pos=m + Tmax + 16)
    model = make_model(cfg, device, dtype, seed=0)
    per_tok_bytes = kv_bytes_per_token(cfg, dtype)
    prefix, gen = dl.make_token_stream(cfg.vocab_size, m, Tmax, seed=0)
    lat_T = min(args.lat_tmax, Tmax)   # per-token latency (sync-each-step) is the costliest probe
    gen_lat = gen[:lat_T]

    print(f"=== Efficiency sweep [{tag}] ===")
    print(f"model d_model={cfg.d_model} L={cfg.n_layers} H={cfg.n_heads} "
          f"head_dim={cfg.head_dim} | m={m} Tmax={Tmax} | threads={torch.get_num_threads()}")

    rows = []
    rawout = {}

    # ----- 1. Memory: analytical + empirical validation ---------------------
    Tgrid = np.array(T_checkpoints)
    mem_full = per_tok_bytes * (m + Tgrid) / 1e6           # MB
    mem_rswa = {n: per_tok_bytes * (m + np.minimum(n, Tgrid)) / 1e6 for n in n_values}
    rawout["Tgrid"] = Tgrid
    rawout["mem_full_MB"] = mem_full
    for n in n_values:
        rawout[f"mem_rswa{n}_MB"] = mem_rswa[n]

    # empirical residual at a few checkpoints (honest: sum view bytes)
    emp_full = dl.empirical_cache_bytes(model, "full", prefix, gen, m, 128, T_checkpoints, device)
    emp_rswa = dl.empirical_cache_bytes(model, "rswa", prefix, gen, m, 128, T_checkpoints, device)
    resid = []
    for T in T_checkpoints:
        af = per_tok_bytes * (m + T)
        ar = per_tok_bytes * (m + min(128, T))
        resid.append((T, emp_full[T] - af, emp_rswa[T] - ar))
    print("  memory residual (empirical - analytical), bytes, should be 0:")
    for T, rf, rr in resid:
        print(f"    T={T:5d}  full Δ={rf:+d}  rswa(n=128) Δ={rr:+d}")
    rawout["mem_residual"] = np.array(resid)
    for T in T_checkpoints:
        rows.append(dict(metric="cache_MB", arm="full", n=-1, T=T, device=args.device,
                         dtype=args.dtype, value=per_tok_bytes * (m + T) / 1e6, spread=0, samples=1))
        rows.append(dict(metric="cache_MB", arm="rswa", n=128, T=T, device=args.device,
                         dtype=args.dtype, value=per_tok_bytes * (m + min(128, T)) / 1e6, spread=0, samples=1))

    # ----- 2. Per-token latency vs position (sync each step) ----------------
    print("  per-token latency curve (full vs rswa n=128) ...")
    lat_runs = {"full": [], "rswa128": []}
    pos_ref = None
    for r in range(args.lat_reps):
        pos, lat = dl.per_token_latency(model, "full", prefix, gen_lat, m, 128, device, warmup=args.warmup)
        lat_runs["full"].append(lat); pos_ref = pos
        pos, lat = dl.per_token_latency(model, "rswa", prefix, gen_lat, m, 128, device, warmup=args.warmup)
        lat_runs["rswa128"].append(lat)
    pos_ref = np.array(pos_ref)
    lat_full = np.array(lat_runs["full"])          # [reps, P]
    lat_rswa = np.array(lat_runs["rswa128"])
    rawout["lat_positions"] = pos_ref
    rawout["lat_full"] = lat_full
    rawout["lat_rswa128"] = lat_rswa
    # headline: latency at the largest position, full vs rswa
    lf_end = robust(lat_full[:, -max(1, lat_full.shape[1] // 20):].ravel())
    lr_end = robust(lat_rswa[:, -max(1, lat_rswa.shape[1] // 20):].ravel())
    lf_start = robust(lat_full[:, : max(1, lat_full.shape[1] // 20)].ravel())
    slowdown = lf_end["median"] / lf_start["median"]
    print(f"    full: {lf_start['median']:.3f} ms (early) -> {lf_end['median']:.3f} ms (T~{lat_T}), "
          f"{slowdown:.2f}x slowdown")
    print(f"    rswa(128): {lr_end['median']:.3f} ms (flat)")
    rows.append(dict(metric="latency_ms_end", arm="full", n=-1, T=lat_T, device=args.device,
                     dtype=args.dtype, value=lf_end["median"], spread=lf_end["iqr"], samples=lf_end["n"]))
    rows.append(dict(metric="latency_ms_end", arm="rswa", n=128, T=lat_T, device=args.device,
                     dtype=args.dtype, value=lr_end["median"], spread=lr_end["iqr"], samples=lr_end["n"]))

    # ----- 3. Throughput vs T (one-sync curve), n-ablation ------------------
    print("  throughput curves (full + rswa n-ablation) ...")
    tps = {"full": []}
    for n in n_values:
        tps[f"rswa{n}"] = []
    for r in range(args.reps):
        cf = dl.throughput_curve(model, "full", prefix, gen, m, 128, device, T_checkpoints)
        tps["full"].append([cf[T] for T in T_checkpoints])
        for n in n_values:
            cr = dl.throughput_curve(model, "rswa", prefix, gen, m, n, device, T_checkpoints)
            tps[f"rswa{n}"].append([cr[T] for T in T_checkpoints])
    for key in tps:
        arr = np.array(tps[key])  # [reps, len(T)]
        rawout[f"tps_{key}"] = arr
        med = np.median(arr, axis=0)
        arm = "full" if key == "full" else "rswa"
        n = -1 if key == "full" else int(key.replace("rswa", ""))
        for j, T in enumerate(T_checkpoints):
            rows.append(dict(metric="throughput_tps", arm=arm, n=n, T=T, device=args.device,
                             dtype=args.dtype, value=float(med[j]),
                             spread=float(np.percentile(arr[:, j], 75) - np.percentile(arr[:, j], 25)),
                             samples=arr.shape[0]))
    tps_full_med = np.median(np.array(tps["full"]), axis=0)
    tps_rswa_med = np.median(np.array(tps["rswa128"]), axis=0)
    decline = tps_full_med[0] / tps_full_med[-1]
    print(f"    full TPS {tps_full_med[0]:.0f} (T={T_checkpoints[0]}) -> "
          f"{tps_full_med[-1]:.0f} (T={T_checkpoints[-1]}), {decline:.2f}x decline")
    print(f"    rswa(128) TPS {tps_rswa_med[0]:.0f} -> {tps_rswa_med[-1]:.0f} (flat); "
          f"R-SWA faster by {tps_rswa_med[-1] / tps_full_med[-1]:.2f}x at T={T_checkpoints[-1]}")

    # ----- 4. Attention-only microbench -------------------------------------
    print("  attention-only microbench ...")
    Ls = [m + t for t in T_checkpoints]
    attn_full = []
    for L in Ls:
        ts = dl.attn_only_latency(cfg.n_heads, cfg.head_dim, L, device, dtype)
        attn_full.append(np.median(ts))
    attn_rswa = {}
    for n in n_values:
        ts = dl.attn_only_latency(cfg.n_heads, cfg.head_dim, m + n, device, dtype)
        attn_rswa[n] = float(np.median(ts))
    rawout["attn_Ls"] = np.array(Ls)
    rawout["attn_full_ms"] = np.array(attn_full)
    rawout["attn_rswa_ms"] = np.array([attn_rswa[n] for n in n_values])
    rawout["attn_rswa_Ls"] = np.array([m + n for n in n_values])

    # ----- save raw + summary ----------------------------------------------
    np.savez(os.path.join(RAW, f"efficiency_{tag}.npz"), **rawout)
    df = pd.DataFrame(rows)
    csv = os.path.join(RESULTS, "summary.csv")
    if os.path.exists(csv):
        df.to_csv(csv, mode="a", header=False, index=False)
    else:
        df.to_csv(csv, index=False)

    # ----- figures ----------------------------------------------------------
    make_figures(tag, args, m, Tmax, T_checkpoints, n_values,
                 mem_full, mem_rswa, pos_ref, lat_full, lat_rswa,
                 tps, Ls, attn_full, attn_rswa)
    print(f"  saved raw, summary rows, and figures for [{tag}].")
    return rawout


def make_figures(tag, args, m, Tmax, Tcps, n_values, mem_full, mem_rswa,
                 pos_ref, lat_full, lat_rswa, tps, Ls, attn_full, attn_rswa):
    Tgrid = np.array(Tcps)

    # fig1 — memory
    plt.figure(figsize=(7, 4.5))
    plt.plot(Tgrid, mem_full, "o-", color="#c0392b", label="full attention  (m+T)")
    plt.plot(Tgrid, mem_rswa[128], "s-", color="#2980b9", label="R-SWA n=128  (m+n)")
    for n in [32, 256]:
        plt.plot(Tgrid, mem_rswa[n], "--", lw=1, alpha=0.6, color="#2980b9")
    ratio = mem_full[-1] / mem_rswa[128][-1]
    plt.annotate(f"{ratio:.0f}× smaller\nat T={Tcps[-1]}", xy=(Tgrid[-1], mem_rswa[128][-1]),
                 xytext=(Tgrid[-1] * 0.45, mem_full[-1] * 0.55),
                 arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9)
    plt.xlabel("output length T (tokens)"); plt.ylabel("KV-cache size (MB)")
    plt.title(f"KV-cache memory vs output length [{tag}]")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(FIGS, f"fig1_memory_{tag}.png"), dpi=130); plt.close()

    # fig2 — latency vs position
    plt.figure(figsize=(7, 4.5))
    for arr, color, lab in [(lat_full, "#c0392b", "full attention"),
                            (lat_rswa, "#2980b9", "R-SWA n=128")]:
        pos_tiled = np.tile(pos_ref, arr.shape[0])
        xs, med, lo, hi = bin_curve(pos_tiled, arr.ravel())
        plt.plot(xs, med, "-", color=color, label=lab)
        plt.fill_between(xs, lo, hi, color=color, alpha=0.18)
    plt.xlabel("decode position t (tokens generated)"); plt.ylabel("per-token latency (ms)")
    plt.title(f"Per-token decode latency vs position [{tag}]\n(median, IQR band)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(FIGS, f"fig2_latency_vs_position_{tag}.png"), dpi=130); plt.close()

    # fig3 — throughput vs T
    plt.figure(figsize=(7, 4.5))
    plt.plot(Tcps, np.median(np.array(tps["full"]), axis=0), "o-", color="#c0392b",
             label="full attention")
    cmap = plt.cm.Blues(np.linspace(0.4, 0.9, len(n_values)))
    for c, n in zip(cmap, n_values):
        plt.plot(Tcps, np.median(np.array(tps[f"rswa{n}"]), axis=0), "s-", color=c,
                 label=f"R-SWA n={n}")
    plt.xlabel("output length T (tokens)"); plt.ylabel("throughput (tokens/sec)")
    plt.title(f"Decode throughput vs output length [{tag}]")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(FIGS, f"fig3_throughput_vs_T_{tag}.png"), dpi=130); plt.close()

    # fig4 — attention-only
    plt.figure(figsize=(7, 4.5))
    plt.plot(Ls, attn_full, "o-", color="#c0392b", label="full: attn at cache len m+T")
    for n in n_values:
        plt.axhline(attn_rswa[n], ls="--", lw=1, alpha=0.7, color="#2980b9")
    plt.scatter([m + n for n in n_values], [attn_rswa[n] for n in n_values],
                color="#2980b9", zorder=5, label="R-SWA: attn at cache len m+n")
    plt.xlabel("KV-cache length (tokens)"); plt.ylabel("attention-only latency (ms)")
    plt.title(f"Attention-only op latency vs cache length [{tag}]\n(no MLP / interpreter dilution)")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(FIGS, f"fig4_attn_only_{tag}.png"), dpi=130); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--tmax", type=int, default=8192)
    ap.add_argument("--lat-tmax", dest="lat_tmax", type=int, default=4096,
                    help="cap for the sync-each-step latency curve (its costliest probe)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--lat-reps", dest="lat_reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=32)
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    run(args)


if __name__ == "__main__":
    main()
