"""Publication-grade figure & 2K visual comparison collage generator for TurboFFC.

Generates:
  1. `results/fig1_pareto_test.png`: Held-out test (n=40) Pareto frontier across
     512 / 1024 / 2048 x (freeform, thin_sparse) with semantic method styling
     and quality bounds (ΔLPIPS <= +0.005 / +0.010).
  2. `results/fig3_kernels_and_ablation.png`: Two-panel systems analysis:
     (a) Triton FourierUnit & Fused-Reflect 3x3 Conv micro-benchmark speedups,
     (b) Additive component ablation at 1024px & 2048px freeform (dev, n=24).
  3. `results/fig4_collage_2k.png`: Crisp side-by-side 2048x2048 held-out test
     visual comparison collage (full view + 512x512 zoomed detail crop) across
     Masked Input, Folded FP16+CG Baseline, TurboFFC Iso, TurboFFC Balanced,
     TurboFFC UltraFast, and Ground Truth for both freeform and thin_sparse.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# Semantic, colorblind-safe Okabe-Ito-inspired palette bound to method meaning
METHOD_STYLE = {
    "stock_fp32_pytorch": ("Stock FP32 PyTorch", "#64748b", "s", 64),
    "strong_baseline_folded_fp16_cudagraph": ("Folded FP16 + CUDA Graph", "#1e293b", "D", 72),
    "turboffc_kernel_exact": ("TurboFFC Exact Kernels (Zero Pruning)", "#0284c7", "^", 76),
    "turboffc_iso": ("TurboFFC Iso-Quality", "#059669", "o", 84),
    "turboffc_balanced": ("TurboFFC Balanced (Primary)", "#d97706", "*", 150),
    "turboffc_ultrafast": ("TurboFFC Ultra-Fast", "#dc2626", "v", 76),
}

METHOD_ORDER = [
    "stock_fp32_pytorch",
    "strong_baseline_folded_fp16_cudagraph",
    "turboffc_kernel_exact",
    "turboffc_iso",
    "turboffc_balanced",
    "turboffc_ultrafast",
]


def plot_test_pareto() -> None:
    log_path = RESULTS_DIR / "experiments.jsonl"
    rows = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    test_rows = [r for r in rows if r.get("split") == "test" and r.get("lpips_alex") is not None]
    if not test_rows:
        print("[skip] no test rows in experiments.jsonl")
        return

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    regimes = ["freeform", "thin_sparse"]
    resolutions = [512, 1024, 2048]

    for ri, reg in enumerate(regimes):
        for ci, res in enumerate(resolutions):
            ax = axes[ri][ci]
            sub = [r for r in test_rows if r["resolution"] == res and r["regime"] == reg]
            latest = {r["name"]: r for r in sub}

            base = latest.get("strong_baseline_folded_fp16_cudagraph")
            if base is not None:
                b_lp = base["lpips_alex"]
                tol = 0.010 if reg == "freeform" else 0.005
                ax.axhline(b_lp, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)
                ax.axhline(b_lp + tol, color="#ef4444", linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
                ax.text(
                    0.98,
                    b_lp + tol,
                    f"+{tol:.3f} ΔLPIPS bound",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=7.5,
                    color="#b91c1c",
                )

            pts = []
            for mkey in METHOD_ORDER:
                if mkey not in latest:
                    continue
                r = latest[mkey]
                label, color, marker, sz = METHOD_STYLE[mkey]
                ax.scatter(
                    r["median_ms"],
                    r["lpips_alex"],
                    c=color,
                    marker=marker,
                    s=sz,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=4,
                    label=label if (ri == 0 and ci == 0) else None,
                )
                pts.append(r)

            # Pareto frontier line (non-dominated: lower ms and lower LPIPS)
            pts_sorted = sorted(pts, key=lambda x: x["median_ms"])
            front = []
            best_y = float("inf")
            for p in pts_sorted:
                if p["lpips_alex"] < best_y:
                    front.append(p)
                    best_y = p["lpips_alex"]
            if len(front) >= 2:
                ax.plot(
                    [p["median_ms"] for p in front],
                    [p["lpips_alex"] for p in front],
                    color="#334155",
                    linestyle="-",
                    linewidth=1.1,
                    alpha=0.5,
                    zorder=2,
                )

            # Annotate Balanced and Iso speedups cleanly without clipping or overlap
            if base is not None:
                for mkey, dx_pts, dy_pts, ha_al in [
                    ("turboffc_balanced", 7, 6, "left"),
                    ("turboffc_iso", 7, -13, "left"),
                ]:
                    if mkey in latest:
                        r = latest[mkey]
                        sp = base["median_ms"] / max(r["median_ms"], 1e-6)
                        ax.annotate(
                            f"{r['median_ms']:.1f} ms ({sp:.1f}×)",
                            (r["median_ms"], r["lpips_alex"]),
                            textcoords="offset points",
                            xytext=(dx_pts, dy_pts),
                            ha=ha_al,
                            fontsize=7.8,
                            fontweight="bold" if mkey == "turboffc_balanced" else "normal",
                            color=METHOD_STYLE[mkey][1],
                        )

            ax.set_xscale("log")
            all_x = [p["median_ms"] for p in pts]
            ax.set_xlim(min(all_x) * 0.78, max(all_x) * 1.22)
            # Clean non-overlapping integer ticks on log axis
            cand_ticks = [5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 800, 1000]
            lo, hi = ax.get_xlim()
            vis_ticks = [t for t in cand_ticks if lo <= t <= hi]
            # Keep at most 6 well-spaced ticks
            if len(vis_ticks) > 6:
                vis_ticks = [t for t in [5, 10, 20, 50, 100, 200, 500, 1000] if lo <= t <= hi]
            ax.set_xticks(vis_ticks)
            ax.set_xticklabels([str(t) for t in vis_ticks], fontsize=8.5)
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

            ymax = max([p["lpips_alex"] for p in pts] + ([base["lpips_alex"] + tol] if base else [0]))
            ax.set_ylim(0.0, ymax * 1.15)
            ax.grid(True, which="major", alpha=0.28)
            ax.grid(True, which="minor", alpha=0.10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            reg_title = "Freeform (DF8K)" if reg == "freeform" else "Thin Sparse Strokes"
            ax.set_title(f"{res}×{res} — {reg_title}", fontsize=10.5, fontweight="bold")
            if ri == 1:
                ax.set_xlabel("Median GPU Latency (ms, log scale, NVIDIA L4)", fontsize=9.5)
            if ci == 0:
                ax.set_ylabel("LPIPS (AlexNet, lower is better)", fontsize=9.5)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=9.0,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle(
        "Held-Out Test Pareto Frontier: Pretrained Big-LaMa Acceleration on NVIDIA L4 (n=40 images, Zero Retraining)",
        fontsize=12.0,
        fontweight="bold",
    )
    out = RESULTS_DIR / "fig1_pareto_test.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {out}")


def plot_kernels_and_ablation() -> None:
    p2_path = RESULTS_DIR / "phase2_kernels.json"
    p3c_path = RESULTS_DIR / "phase3c_dev_ablation.json"
    if not p2_path.exists() or not p3c_path.exists():
        print("[skip] missing phase2_kernels.json or phase3c_dev_ablation.json")
        return

    p2 = json.loads(p2_path.read_text())
    p3c = json.loads(p3c_path.read_text())

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), gridspec_kw={"width_ratios": [1.0, 1.25]}, constrained_layout=True)

    # Panel A: Triton Kernel Micro-Benchmark Speedups (FourierUnit + 3x3 Reflect Conv)
    ax = axes[0]
    fu_rows = p2["spectral_kernel_bench"]
    c3_rows = p2["tile_sparse_conv_bench"]

    def get_fu_sp(shape: str, r: float) -> float:
        for x in fu_rows:
            if x["shape"] == shape and abs(x["radius"] - r) < 1e-6 and x["kernel"] == "turboffc_auto":
                return float(x["speedup_vs_ref"])
        return 1.0

    def get_c3_sp(shape: str, ch: str, dens: float) -> float:
        for x in c3_rows:
            if x["shape"] == shape and x["channels"] == ch and abs(x["target_density"] - dens) < 1e-6:
                return float(x["speedup"])
        return 1.0

    cats = [
        "FU 64×64\nr=1.0",
        "FU 64×64\nr=0.5",
        "FU 256×256\nr=1.0",
        "FU 256×256\nr=0.5",
        "FU 256×256\nr=0.25",
        "3×3 384→128\n100% dense",
        "3×3 384→128\n25% sparse",
        "3×3 384→128\n12% sparse",
    ]
    vals = [
        get_fu_sp("64x64", 1.0),
        get_fu_sp("64x64", 0.5),
        get_fu_sp("256x256", 1.0),
        get_fu_sp("256x256", 0.5),
        get_fu_sp("256x256", 0.25),
        get_c3_sp("256x256", "384->128", 1.00),
        get_c3_sp("256x256", "384->128", 0.25),
        get_c3_sp("256x256", "384->128", 0.10),
    ]
    bar_colors = ["#0284c7"] * 5 + ["#059669"] * 3
    y_pos = np.arange(len(cats))
    bars = ax.barh(y_pos, vals, color=bar_colors, height=0.65, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.18)
    ax.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.0)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}×", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Speedup vs PyTorch / cuDNN Reference (×, NVIDIA L4)", fontsize=9.5)
    ax.set_title("(a) Custom Triton Kernel Micro-Benchmark Speedups", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Additive Component Ablation (2048px freeform dev, n=24)
    ax2 = axes[1]
    abl = p3c["ablation_and_lock"]
    # Load strong baseline dev 2048 freeform
    exp_rows = [json.loads(l) for l in (RESULTS_DIR / "experiments.jsonl").read_text().splitlines() if l.strip()]
    base2k = [r for r in exp_rows if r["name"] == "strong_baseline_folded_fp16_cudagraph" and r["split"] == "dev" and r["resolution"] == 2048 and r["regime"] == "freeform"][-1]

    def find_abl(tag: str) -> dict:
        for r in abl:
            if r["name"] == tag and r["resolution"] == 2048 and r["regime"] == "freeform":
                return r
        raise KeyError(tag)

    steps = [
        ("Baseline\nFP16+CG", base2k["median_ms"], 0.0),
        ("+ Triton\nKernels", find_abl("abl_1_triton_exact_18blk")["median_ms"], find_abl("abl_1_triton_exact_18blk")["delta_lpips"]),
        ("+ Spec.\nPruning", find_abl("abl_2a_p1_20fu_triton")["median_ms"], find_abl("abl_2a_p1_20fu_triton")["delta_lpips"]),
        ("+ Coarse\nS=768", find_abl("abl_3_ms_coarse_only")["median_ms"], find_abl("abl_3_ms_coarse_only")["delta_lpips"]),
        ("+ Seam\nBlend", find_abl("abl_4_ms_plus_seam")["median_ms"], find_abl("abl_4_ms_plus_seam")["delta_lpips"]),
        ("+ Patch-HF\n(Balanced)", find_abl("abl_5_ms_seam_patchhf")["median_ms"], find_abl("abl_5_ms_seam_patchhf")["delta_lpips"]),
    ]
    x = np.arange(len(steps))
    ms_vals = [s[1] for s in steps]
    dlp_vals = [s[2] for s in steps]

    bars2 = ax2.bar(x, ms_vals, width=0.52, color="#3b82f6", alpha=0.82, label="Median Latency (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in steps], fontsize=8.5)
    ax2.set_ylabel("Median GPU Latency (ms, 2048×2048)", color="#1d4ed8", fontsize=9.5)
    ax2.set_ylim(0, max(ms_vals) * 1.18)
    for bar, v in zip(bars2, ms_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 14, f"{v:.0f} ms", ha="center", va="bottom", fontsize=8.0, color="#1e3a8a", fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, dlp_vals, color="#dc2626", marker="o", linewidth=2.1, markersize=6.5, label="ΔLPIPS vs Baseline", zorder=5)
    ax2_r.axhline(0.010, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.6)
    ax2_r.text(5.38, 0.01015, "+0.010 bound", ha="right", va="bottom", fontsize=7.5, color="#b91c1c")
    ax2_r.axhline(0.0, color="#64748b", linestyle=":", linewidth=0.9)
    ax2_r.set_ylabel("ΔLPIPS vs Folded FP16+CG (lower is better)", color="#b91c1c", fontsize=9.5)
    ax2_r.set_ylim(-0.003, 0.0155)
    label_offsets = [(0, 10), (0, -14), (24, -4), (0, 9), (0, 9), (0, -15)]
    for xi, dlp, (dx, dy) in zip(x, dlp_vals, label_offsets):
        ax2_r.annotate(
            f"{dlp:+.4f}",
            (xi, dlp),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=8.0,
            color="#991b1b",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
        )

    ax2.set_title("(b) Additive Ablation at 2048×2048 Freeform (dev, n=24)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    out = RESULTS_DIR / "fig3_kernels_and_ablation.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {out}")


def make_2k_visual_collage() -> None:
    """Builds a crisp side-by-side 2048x2048 held-out test collage from saved visual strips.

    Each saved strip in `results/visuals/<method>/<id>_2048_<regime>.png` contains
    4 horizontal 2048x2048 panels: [Masked | Pred | GT | 5x Diff].
    We extract: Masked, Folded FP16+CG Pred, TurboFFC Iso Pred, TurboFFC Balanced Pred,
    TurboFFC UltraFast Pred, and Ground Truth — displaying both a full-image row and a
    zoomed 512x512 high-frequency hole crop for 1 freeform and 1 thin_sparse test image.
    """
    vis_root = RESULTS_DIR / "visuals"
    methods = [
        ("strong_baseline_folded_fp16_cudagraph", "Folded FP16+CG\n(Baseline)"),
        ("turboffc_iso", "TurboFFC Iso"),
        ("turboffc_balanced", "TurboFFC Balanced"),
        ("turboffc_ultrafast", "TurboFFC UltraFast"),
    ]
    # Find available test 2048 strips
    base_dir = vis_root / "strong_baseline_folded_fp16_cudagraph"
    if not base_dir.exists():
        print("[skip] visuals directory missing")
        return

    # Load test latency lookup for panel titles
    exp_rows = [json.loads(l) for l in (RESULTS_DIR / "experiments.jsonl").read_text().splitlines() if l.strip()]
    test_map = {
        (r["name"], r["resolution"], r["regime"]): r
        for r in exp_rows
        if r.get("split") == "test"
    }

    fig, axes = plt.subplots(4, 6, figsize=(16.5, 11.4), constrained_layout=True)
    col_titles = [
        "Masked Input",
        "Folded FP16+CG\n(Strong Baseline)",
        "TurboFFC Iso",
        "TurboFFC Balanced\n(Primary)",
        "TurboFFC UltraFast",
        "Ground Truth",
    ]

    # Pick 1 freeform and 1 thin_sparse test image at 2048px
    reg_specs = [("freeform", "Freeform (DF8K)"), ("thin_sparse", "Thin Sparse")]
    row_cursor = 0
    for reg, reg_label in reg_specs:
        cands = sorted(base_dir.glob(f"test_*_2048_{reg}.png"))
        if not cands:
            print(f"[skip] no test 2048 visuals for {reg}")
            return
        # Pick index 1 (or 0) for rich texture
        strip_name = cands[min(1, len(cands) - 1)].name
        img_id = strip_name.split("_2048_")[0]

        def split_strip(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            arr = np.asarray(Image.open(p).convert("RGB"))
            h, w4, _ = arr.shape
            w = w4 // 4
            return arr[:, 0:w], arr[:, w : 2 * w], arr[:, 2 * w : 3 * w]

        masked_img, base_pred, gt_img = split_strip(base_dir / strip_name)
        preds = [base_pred]
        for mkey, _ in methods[1:]:
            _, pred_m, _ = split_strip(vis_root / mkey / strip_name)
            preds.append(pred_m)

        # Find a 512x512 crop centered on a dense masked region (magenta pixels [255, 48, 128])
        is_m = (masked_img[:, :, 0] > 240) & (masked_img[:, :, 1] < 65) & (masked_img[:, :, 2] > 110)
        ys, xs = np.where(is_m)
        if len(ys) > 0:
            cy = int(np.clip(np.median(ys), 256, 2048 - 256))
            cx = int(np.clip(np.median(xs), 256, 2048 - 256))
        else:
            cy, cx = 1024, 1024
        y0, y1, x0, x1 = cy - 256, cy + 256, cx - 256, cx + 256

        panels_full = [masked_img] + preds + [gt_img]
        panels_crop = [p[y0:y1, x0:x1] for p in panels_full]

        for ci in range(6):
            # Full 2K row (downsampled cleanly for display)
            ax_f = axes[row_cursor][ci]
            thumb = np.asarray(Image.fromarray(panels_full[ci]).resize((512, 512), Image.Resampling.LANCZOS))
            ax_f.imshow(thumb)
            # Draw crop box on Masked Input
            if ci == 0:
                rect = plt.Rectangle((x0 / 4, y0 / 4), 128, 128, linewidth=1.8, edgecolor="#facc15", facecolor="none")
                ax_f.add_patch(rect)
            ax_f.set_xticks([])
            ax_f.set_yticks([])
            if row_cursor == 0:
                ax_f.set_title(col_titles[ci], fontsize=10.0, fontweight="bold")
            if ci == 0:
                ax_f.set_ylabel(f"{reg_label}\nFull 2048×2048\n({img_id})", fontsize=9.0, fontweight="bold")
            # Show exact test ms under each method panel
            if 1 <= ci <= 4:
                mkey = methods[ci - 1][0]
                rec = test_map.get((mkey, 2048, reg))
                if rec is not None:
                    b_rec = test_map.get(("strong_baseline_folded_fp16_cudagraph", 2048, reg))
                    sp_str = f" ({b_rec['median_ms']/rec['median_ms']:.1f}×)" if (b_rec and ci > 1) else ""
                    ax_f.set_xlabel(f"{rec['median_ms']:.1f} ms{sp_str} | LPIPS {rec['lpips_alex']:.4f}", fontsize=8.0)

            # Zoomed 512x512 native 1:1 crop row
            ax_c = axes[row_cursor + 1][ci]
            ax_c.imshow(panels_crop[ci])
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            if ci == 0:
                ax_c.set_ylabel(f"{reg_label}\n512×512 Native Crop\n(1:1 Pixels)", fontsize=9.0, fontweight="bold")

        row_cursor += 2

    fig.suptitle(
        "Held-Out 2048×2048 Visual Comparison on NVIDIA L4 (Full 2K Canvas & 1:1 Native 512×512 Hole Crops)",
        fontsize=12.5,
        fontweight="bold",
    )
    out = RESULTS_DIR / "fig4_collage_2k.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {out}")


def main() -> None:
    plot_test_pareto()
    plot_kernels_and_ablation()
    make_2k_visual_collage()


if __name__ == "__main__":
    main()
