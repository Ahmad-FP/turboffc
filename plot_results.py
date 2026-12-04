"""Publication-grade figure generator for Qualia Autoresearch submissions.

Reads:
  - `results/experiments.jsonl` -> `results/fig1_pareto.png`
  - `results/spectral_sensitivity.json` -> `results/fig2_spectral_heatmap.png`
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def plot_pareto(log_path: Path = RESULTS_DIR / "experiments.jsonl") -> None:
    if not log_path.exists():
        print(f"[skip] no {log_path}")
        return
    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("lpips_alex") is not None]
    if not rows:
        print("[skip] no rows with lpips_alex")
        return

    combos = sorted({(r["resolution"], r["regime"], r["split"]) for r in rows})
    ncols = min(3, len(combos))
    nrows = (len(combos) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.4 * nrows), squeeze=False)

    for idx, (res, reg, split) in enumerate(combos):
        ax = axes[idx // ncols][idx % ncols]
        sub = [r for r in rows if (r["resolution"], r["regime"], r["split"]) == (res, reg, split)]
        # Keep latest run per experiment name
        latest = {r["name"]: r for r in sub}
        pts = sorted(latest.values(), key=lambda r: r["median_ms"])

        xs = [p["median_ms"] for p in pts]
        ys = [p["lpips_alex"] for p in pts]
        ax.scatter(xs, ys, s=64, zorder=3)
        for p in pts:
            ax.annotate(
                f"{p['name']}\n({p['median_ms']:.1f}ms)",
                (p["median_ms"], p["lpips_alex"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
            )

        # Draw Pareto front (lower ms AND lower LPIPS)
        front = []
        best_y = float("inf")
        for p in pts:
            if p["lpips_alex"] < best_y:
                front.append(p)
                best_y = p["lpips_alex"]
        if len(front) >= 2:
            ax.plot(
                [p["median_ms"] for p in front],
                [p["lpips_alex"] for p in front],
                linestyle="--",
                linewidth=1.6,
                label="Pareto frontier",
            )
            ax.legend(fontsize=8)

        ax.set_xscale("log")
        ax.set_xlabel("Median GPU Latency (ms, log scale) — lower is faster")
        ax.set_ylabel("LPIPS (AlexNet) — lower is better")
        ax.set_title(f"{res}×{res} | {reg} ({split})")
        ax.grid(True, which="both", alpha=0.3)

    for j in range(len(combos), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle("Spectral-Spatial TurboFFC Pareto Frontier (Pretrained Big-LaMa, Zero Retraining)", fontsize=12)
    fig.tight_layout()
    out = RESULTS_DIR / "fig1_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[ok] wrote {out}")


def plot_spectral_heatmap(probe_path: Path = RESULTS_DIR / "spectral_sensitivity.json") -> None:
    if not probe_path.exists():
        print(f"[skip] no {probe_path}")
        return
    data = json.loads(probe_path.read_text())

    # 1. Per-layer Fourier drop sensitivity (18 blocks x 2 convs)
    layer_drops = data.get("single_layer_fu_drop", [])
    block_drops = data.get("single_block_drop", [])
    radii_sweep = data.get("global_radius_sweep", [])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    if layer_drops:
        mat = np.zeros((18, 2), dtype=np.float64)
        for row in layer_drops:
            li = int(row["layer_idx"])
            mat[li // 2, li % 2] = float(row["delta_lpips"])
        im = axes[0].imshow(mat, aspect="auto", cmap="magma")
        axes[0].set_yticks(range(18))
        axes[0].set_yticklabels([f"B{i}" for i in range(18)], fontsize=8)
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels(["conv1 FU", "conv2 FU"])
        axes[0].set_title("ΔLPIPS When Zeroing Each FourierUnit\n(36 FFC Layers)")
        fig.colorbar(im, ax=axes[0], label="ΔLPIPS (lower = more redundant)")

    if block_drops:
        b_idx = [r["block_idx"] for r in block_drops]
        b_dlp = [r["delta_lpips"] for r in block_drops]
        axes[1].bar(b_idx, b_dlp, color="#3b82f6")
        axes[1].set_xlabel("FFCResnetBlock Index (0..17)")
        axes[1].set_ylabel("ΔLPIPS When Skipping Entire Block")
        axes[1].set_title("Block Depth Redundancy (18 FFC Blocks)")
        axes[1].grid(True, axis="y", alpha=0.3)

    if radii_sweep:
        rs = [r["radius"] for r in radii_sweep]
        dl = [r["delta_lpips"] for r in radii_sweep]
        ms = [r["median_ms"] for r in radii_sweep]
        ax2 = axes[2]
        l1 = ax2.plot(rs, dl, marker="o", color="#ef4444", label="ΔLPIPS vs Full Spectrum")
        ax2.set_xlabel("Normalized 2D Fourier Cutoff Radius r (0=no FFT, 1=full)")
        ax2.set_ylabel("ΔLPIPS", color="#ef4444")
        ax2.grid(True, alpha=0.3)
        ax3 = ax2.twinx()
        l2 = ax3.plot(rs, ms, marker="s", linestyle="--", color="#10b981", label="Median GPU ms")
        ax3.set_ylabel("Median GPU Latency (ms)", color="#10b981")
        ax2.set_title("Global Spectral Cutoff Trade-Off")
        lines = l1 + l2
        ax2.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

    fig.suptitle("Mechanistic Spectral-Depth Map of Pretrained Big-LaMa (18 FFCResnetBlocks)", fontsize=12)
    fig.tight_layout()
    out = RESULTS_DIR / "fig2_spectral_heatmap.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[ok] wrote {out}")


def main() -> None:
    plot_pareto()
    plot_spectral_heatmap()


if __name__ == "__main__":
    main()
