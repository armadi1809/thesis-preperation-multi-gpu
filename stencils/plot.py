#!/usr/bin/env python3
"""Summarise and plot stencil benchmark CSVs produced by `make benchmark`.

Usage: python3 plot.py [results.csv ...] [--out plots]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

KEYS = ["variant", "prefetch", "gpus", "n", "k"]


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "prefetch" not in df:
        df["prefetch"] = 0  # CSVs from before the prefetch variants existed
    df["prefetch"] = df["prefetch"].fillna(0).astype(int)
    return df


def summarise(df):
    s = df.groupby(KEYS)["ms"].agg(["median", "min", "max"]).reset_index()
    # Effective bandwidth: each iteration reads and writes n floats.
    s["gbps"] = 2 * 4 * s["n"] * s["k"] / (s["median"] * 1e6)
    return s


def label(variant, prefetch, gpus=None):
    name = variant + ("+prefetch" if prefetch else "")
    return name if gpus is None else f"{name}, {gpus} GPU"


def print_table(s):
    configs = s[["variant", "prefetch", "gpus"]].drop_duplicates().sort_values(
        ["prefetch", "variant", "gpus"]).itertuples(index=False)
    configs = list(configs)
    header = ["n", "k"] + [label(*c) for c in configs]
    print("Median time (ms)\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for (n, k), grp in s.groupby(["n", "k"]):
        cells = []
        for c in configs:
            row = grp[(grp.variant == c.variant) & (grp.prefetch == c.prefetch) & (grp.gpus == c.gpus)]
            cells.append(f"{row['median'].iloc[0]:.2f}" if len(row) else "-")
        print(f"| {n} | {k} | " + " | ".join(cells) + " |")


def per_k_axes(ks):
    fig, axes = plt.subplots(1, len(ks), figsize=(6 * len(ks), 4.5), squeeze=False)
    return fig, dict(zip(ks, axes[0]))


def style(variant, prefetch, gpus):
    colors = {("direct", 0): "C0", ("buffered", 0): "C1",
              ("direct", 1): "C2", ("buffered", 1): "C3"}
    return dict(color=colors.get((variant, prefetch)),
                linestyle="-" if gpus == 1 else "--", marker="o")


def plot_metric(s, ks, column, ylabel, title, path, errorbars=False):
    fig, axes = per_k_axes(ks)
    for (variant, prefetch, gpus), grp in s.groupby(["variant", "prefetch", "gpus"]):
        for k, ax in axes.items():
            g = grp[grp.k == k].sort_values("n")
            yerr = [g["median"] - g["min"], g["max"] - g["median"]] if errorbars else None
            ax.errorbar(g["n"], g[column], yerr=yerr, capsize=3,
                        label=label(variant, prefetch, gpus), **style(variant, prefetch, gpus))
    for k, ax in axes.items():
        ax.set(xscale="log", yscale="log", xlabel="n (elements)", ylabel=ylabel,
               title=f"{title}, k={k}")
        ax.grid(True, which="both", alpha=0.3)
    axes[ks[0]].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_speedup(s, ks, path):
    base = s[s.gpus == 1].set_index(["variant", "prefetch", "n", "k"])["median"]
    multi = s[s.gpus > 1].copy()
    if multi.empty:
        return
    multi["speedup"] = [base.get((r.variant, r.prefetch, r.n, r.k)) / r.median
                        for r in multi.itertuples()]
    fig, axes = per_k_axes(ks)
    for (variant, prefetch, gpus), grp in multi.groupby(["variant", "prefetch", "gpus"]):
        for k, ax in axes.items():
            g = grp[grp.k == k].sort_values("n")
            ax.plot(g["n"], g["speedup"], label=label(variant, prefetch, gpus),
                    **style(variant, prefetch, gpus))
    for k, ax in axes.items():
        ax.axhline(1, color="grey", linewidth=1)
        ax.set(xscale="log", xlabel="n (elements)", ylabel="speedup vs 1 GPU",
               title=f"Multi-GPU speedup, k={k}")
        ax.grid(True, which="both", alpha=0.3)
    axes[ks[0]].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", default=["benchmark_results.csv"])
    ap.add_argument("--out", default="plots")
    args = ap.parse_args()

    s = summarise(load(args.csv))
    ks = sorted(s.k.unique())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print_table(s)
    plot_metric(s, ks, "median", "time (ms)", "Execution time", out / "time.png", errorbars=True)
    plot_metric(s, ks, "gbps", "effective GB/s", "Effective bandwidth", out / "bandwidth.png")
    plot_speedup(s, ks, out / "speedup.png")
    print(f"\nPlots written to {out}/")


if __name__ == "__main__":
    main()
