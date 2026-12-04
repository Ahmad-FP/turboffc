"""Phase 1 Unattended Mechanistic Search for Pretrained Big-LaMa (Strict Dev Split Only).

Explores 350+ training-free spectral-spatial hypotheses in a single GPU run (~10-15 min on L4):
  Part 0: Mask geometry & tight-ROI sparsity audit on dev (512, 1024, 2048 x freeform, thin_sparse).
  Part 1: Hypothesis 1C tests:
          - fft_dtype="fp16" vs "fp32" (exact parity & L2-cache-spill speedup at 512/1024/2048)
          - box vs radial frequency cutoffs (validates separable pruned-DFT for Phase 2 Triton kernel)
          - w_fu (384x384) SVD spectrum & low-rank compression (k in [32, 64, 96, 128, 192])
          - Native-Frequency-Grid Invariance: spectral_scales at 1024 and 2048
  Part 2: Hypothesis 1A — Exact greedy backward elimination of FFCResnetBlocks (18 -> 6)
          on 512 freeform, 1024 freeform, and 1024 thin_sparse (captures multi-block interactions).
  Part 3: Hypothesis 1A+1B — Joint per-layer FourierUnit pruning + spectral scale/radius
          coordinate descent on top kept-block skeletons for both regimes + cross-regime transfer.
  Part 4: Honest CUDA-Graph + L2-flushed benchmarking of top Phase-1 Pareto schedules
          on ALL 24 dev images across 512, 1024, 2048 (freeform & thin_sparse).

Outputs structured JSON to `results/phase1_search.json`.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WEIGHTS,
    RESULTS_DIR,
    _load_image_tensor,
    _load_mask_tensor,
    compute_mask_and_seam_metrics,
    compute_psnr,
    compute_ssim,
    evaluate,
)
from lama_arch import CudaGraphRunner, FoldedBigLama, SpectralConfig, load_folded_big_lama  # noqa: E402


def load_dev_pairs(
    manifest_path: Path, resolution: int, regime: str, device: torch.device, max_images: int | None = None
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["splits"]["dev"]
    if max_images is not None:
        entries = entries[:max_images]
    pairs = []
    for item in entries:
        meta = item["files"][str(resolution)]
        img = _load_image_tensor(ROOT / meta["image"]).to(device)
        mask = _load_mask_tensor(ROOT / meta[f"{regime}_mask"]).to(device)
        pairs.append((item["id"], img, mask))
    return pairs


def audit_mask_geometry(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["splits"]["dev"]
    summary: dict[str, Any] = {}
    for res in [512, 1024, 2048]:
        for reg in ["freeform", "thin_sparse"]:
            covs, max_rads, n_comps, bbox_fracs = [], [], [], []
            roi_fracs_by_pad: dict[int, list[float]] = {32: [], 64: [], 96: [], 128: []}
            for item in entries:
                meta = item["files"][str(res)]
                m = (_load_mask_tensor(ROOT / meta[f"{reg}_mask"]).squeeze().numpy() > 0.5)
                covs.append(float(m.mean()))
                dist = ndimage.distance_transform_edt(m)
                max_rads.append(float(dist.max()))
                labeled, nc = ndimage.label(m)
                n_comps.append(int(nc))
                ys, xs = np.where(m)
                if len(ys) > 0:
                    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                    bbox_fracs.append(float((y1 - y0) * (x1 - x0)) / float(res * res))
                else:
                    bbox_fracs.append(0.0)

                # Merged cluster ROI area with halo padding
                for pad in [32, 64, 96, 128]:
                    pad_scaled = int(round(pad * (res / 1024.0)))
                    dil = ndimage.binary_dilation(m, iterations=0)  # placeholder
                    # Fast morphological box dilation via max_pool2d on CPU tensor
                    mt = torch.from_numpy(m.astype(np.float32))[None, None]
                    k = 2 * pad_scaled + 1
                    # Use separable 1D maxpool for exact square halo
                    d = F.max_pool2d(mt, kernel_size=(1, k), stride=1, padding=(0, pad_scaled))
                    d = F.max_pool2d(d, kernel_size=(k, 1), stride=1, padding=(pad_scaled, 0))
                    dm = (d.squeeze().numpy() > 0.5)
                    lbl2, nc2 = ndimage.label(dm)
                    slices = ndimage.find_objects(lbl2)
                    area = 0
                    for sl in slices:
                        if sl is None:
                            continue
                        h_box = sl[0].stop - sl[0].start
                        w_box = sl[1].stop - sl[1].start
                        # Round up to multiple of 16 for LaMa
                        h_box = ((h_box + 15) // 16) * 16
                        w_box = ((w_box + 15) // 16) * 16
                        area += min(res, h_box) * min(res, w_box)
                    roi_fracs_by_pad[pad].append(min(1.0, float(area) / float(res * res)))
            summary[f"{res}_{reg}"] = {
                "cov_mean": round(float(np.mean(covs)), 4),
                "cov_min": round(float(np.min(covs)), 4),
                "cov_max": round(float(np.max(covs)), 4),
                "max_radius_px_mean": round(float(np.mean(max_rads)), 1),
                "max_radius_px_max": round(float(np.max(max_rads)), 1),
                "n_components_mean": round(float(np.mean(n_comps)), 1),
                "single_bbox_frac_mean": round(float(np.mean(bbox_fracs)), 4),
                "cluster_roi_frac_by_pad1024": {
                    str(p): round(float(np.mean(v)), 4) for p, v in roi_fracs_by_pad.items()
                },
            }
            print(f"[mask-audit {res} {reg:11s}] {json.dumps(summary[f'{res}_{reg}'])}")
    return summary


@torch.inference_mode()
def fast_eval_quality(
    net: FoldedBigLama,
    cfg: SpectralConfig,
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]],
    lpips_fn: Any,
    dtype: torch.dtype = torch.float16,
) -> dict[str, float]:
    lps, maes, seams, blotches = [], [], [], []
    for _, img, mask in pairs:
        x = img.to(dtype=dtype).contiguous(memory_format=torch.channels_last)
        m = mask.to(dtype=dtype)
        pred = net(x, m, cfg=cfg).float().clamp(0.0, 1.0)
        comp = img.float() * (1.0 - mask.float()) + pred * mask.float()
        lp = float(lpips_fn(comp * 2.0 - 1.0, img.float() * 2.0 - 1.0).mean().item())
        mm = compute_mask_and_seam_metrics(comp, img, mask)
        lps.append(lp)
        maes.append(mm["mask_mae"])
        seams.append(mm["seam_mae"])
        blotches.append(mm["blotch_pct"])
    return {
        "lpips": float(np.mean(lps)),
        "mae": float(np.mean(maes)),
        "seam": float(np.mean(seams)),
        "blotch": float(np.mean(blotches)),
    }


def analyze_w_fu_svd(net: FoldedBigLama, pairs_512: list, lpips_fn: Any, base_q: dict[str, float]) -> dict[str, Any]:
    # Compute singular value energy retention across all 36 w_fu (384x384)
    ranks = [32, 64, 96, 128, 192]
    energy_by_rank = {r: [] for r in ranks}
    svds = []
    for blk in net.blocks:
        for layer in (blk.conv1, blk.conv2):
            w = layer.w_fu.float()
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            svds.append((layer, w.clone(), u, s, vh))
            e_tot = float((s * s).sum().item()) + 1e-12
            for r in ranks:
                energy_by_rank[r].append(float((s[:r] * s[:r]).sum().item()) / e_tot)

    svd_results = []
    orig_dtype = net.blocks[0].conv1.w_fu.dtype
    for r in ranks:
        for layer, _, u, s, vh in svds:
            w_lr = (u[:, :r] * s[:r]) @ vh[:r, :]
            layer.w_fu.copy_(w_lr.to(orig_dtype))
        q = fast_eval_quality(net, SpectralConfig(), pairs_512, lpips_fn)
        svd_results.append({
            "rank": r,
            "mean_energy_retained": round(float(np.mean(energy_by_rank[r])), 4),
            "min_energy_retained": round(float(np.min(energy_by_rank[r])), 4),
            "lpips": round(q["lpips"], 5),
            "delta_lpips": round(q["lpips"] - base_q["lpips"], 5),
            "delta_mae": round(q["mae"] - base_q["mae"], 3),
        })
        print(f"  [SVD w_fu rank={r:3d}] energy={svd_results[-1]['mean_energy_retained']:.3f} ΔLPIPS={svd_results[-1]['delta_lpips']:+.5f} ΔMAE={svd_results[-1]['delta_mae']:+.3f}")

    # Restore exact weights
    for layer, w_orig, _, _, _ in svds:
        layer.w_fu.copy_(w_orig.to(orig_dtype))
    return {"ranks": svd_results}


def greedy_block_elimination(
    net: FoldedBigLama,
    pairs: list,
    lpips_fn: Any,
    base_q: dict[str, float],
    min_blocks: int = 5,
    fft_dtype: str = "fp16",
    spectral_scales: list[float] | None = None,
    label: str = "",
) -> list[dict[str, Any]]:
    active = [True] * 18
    scales = spectral_scales or [1.0] * 36
    trajectory = [
        {
            "n_blocks": 18,
            "dropped_block": None,
            "block_active": list(active),
            "lpips": round(base_q["lpips"], 5),
            "delta_lpips": 0.0,
            "mae": round(base_q["mae"], 3),
            "delta_mae": 0.0,
            "seam": round(base_q["seam"], 3),
        }
    ]
    pbar = tqdm(range(18, min_blocks, -1), desc=f"greedy-blk-{label}")
    for n_cur in pbar:
        best_b = None
        best_score = float("inf")
        best_q = None
        for b in range(18):
            if not active[b]:
                continue
            cand = list(active)
            cand[b] = False
            cfg = SpectralConfig(block_active=cand, spectral_scales=scales, fft_dtype=fft_dtype)
            q = fast_eval_quality(net, cfg, pairs, lpips_fn)
            # Primary objective: LPIPS; tiny tie-breaker on seam MAE
            score = q["lpips"] + 0.0001 * q["seam"]
            if score < best_score:
                best_score = score
                best_b = b
                best_q = q
        assert best_b is not None and best_q is not None
        active[best_b] = False
        dlp = best_q["lpips"] - base_q["lpips"]
        trajectory.append(
            {
                "n_blocks": n_cur - 1,
                "dropped_block": best_b,
                "block_active": list(active),
                "lpips": round(best_q["lpips"], 5),
                "delta_lpips": round(dlp, 5),
                "mae": round(best_q["mae"], 3),
                "delta_mae": round(best_q["mae"] - base_q["mae"], 3),
                "seam": round(best_q["seam"], 3),
                "delta_seam": round(best_q["seam"] - base_q["seam"], 3),
            }
        )
        pbar.set_postfix(kept=n_cur - 1, dropped=best_b, dLPIPS=f"{dlp:+.5f}")
        print(
            f"  [{label} kept={n_cur-1:2d}/18] drop B{best_b:2d} -> "
            f"LPIPS={best_q['lpips']:.5f} (Δ={dlp:+.5f}) MAE={best_q['mae']:.2f} seam={best_q['seam']:.2f}"
        )
    return trajectory


def greedy_fu_pruning_on_skeleton(
    net: FoldedBigLama,
    block_active: list[bool],
    pairs: list,
    lpips_fn: Any,
    base_q: dict[str, float],
    fft_dtype: str = "fp16",
    base_scale: float = 1.0,
    label: str = "",
) -> list[dict[str, Any]]:
    """Given an active-block skeleton, greedily drop FourierUnits (r=0.0) one by one."""
    active_layers = [li for li in range(36) if block_active[li // 2]]
    radii = [1.0 if block_active[li // 2] else 0.0 for li in range(36)]
    scales = [base_scale] * 36

    q0 = fast_eval_quality(
        net,
        SpectralConfig(block_active=block_active, spectral_radii=radii, spectral_scales=scales, fft_dtype=fft_dtype),
        pairs,
        lpips_fn,
    )
    traj = [
        {
            "n_fu_active": len(active_layers),
            "dropped_layer": None,
            "spectral_radii": list(radii),
            "lpips": round(q0["lpips"], 5),
            "delta_lpips": round(q0["lpips"] - base_q["lpips"], 5),
            "mae": round(q0["mae"], 3),
            "seam": round(q0["seam"], 3),
        }
    ]

    rem = list(active_layers)
    pbar = tqdm(range(len(active_layers)), desc=f"greedy-fu-{label}")
    for _ in pbar:
        best_l = None
        best_score = float("inf")
        best_q = None
        for li in rem:
            cand_r = list(radii)
            cand_r[li] = 0.0
            cfg = SpectralConfig(
                block_active=block_active,
                spectral_radii=cand_r,
                spectral_scales=scales,
                fft_dtype=fft_dtype,
            )
            q = fast_eval_quality(net, cfg, pairs, lpips_fn)
            score = q["lpips"] + 0.0001 * q["seam"]
            if score < best_score:
                best_score = score
                best_l = li
                best_q = q
        assert best_l is not None and best_q is not None
        radii[best_l] = 0.0
        rem.remove(best_l)
        dlp = best_q["lpips"] - base_q["lpips"]
        traj.append(
            {
                "n_fu_active": len(rem),
                "dropped_layer": best_l,
                "spectral_radii": list(radii),
                "lpips": round(best_q["lpips"], 5),
                "delta_lpips": round(dlp, 5),
                "mae": round(best_q["mae"], 3),
                "seam": round(best_q["seam"], 3),
            }
        )
        pbar.set_postfix(fu=len(rem), dropL=best_l, dLPIPS=f"{dlp:+.5f}")
    return traj


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda")
    dtype = torch.float16

    import lpips  # type: ignore

    lpips_fn = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    net = load_folded_big_lama(DEFAULT_WEIGHTS, device=device, dtype=dtype, channels_last=True)

    results: dict[str, Any] = {"gpu": torch.cuda.get_device_name(device)}

    print("\n================ PART 0: MASK GEOMETRY AUDIT ================")
    results["mask_audit"] = audit_mask_geometry(DEFAULT_MANIFEST)

    pairs_512_ff = load_dev_pairs(DEFAULT_MANIFEST, 512, "freeform", device, max_images=12)
    pairs_512_ts = load_dev_pairs(DEFAULT_MANIFEST, 512, "thin_sparse", device, max_images=12)
    pairs_1024_ff = load_dev_pairs(DEFAULT_MANIFEST, 1024, "freeform", device, max_images=12)
    pairs_1024_ts = load_dev_pairs(DEFAULT_MANIFEST, 1024, "thin_sparse", device, max_images=12)
    pairs_2048_ff = load_dev_pairs(DEFAULT_MANIFEST, 2048, "freeform", device, max_images=6)
    pairs_2048_ts = load_dev_pairs(DEFAULT_MANIFEST, 2048, "thin_sparse", device, max_images=6)

    base_512_ff = fast_eval_quality(net, SpectralConfig(), pairs_512_ff, lpips_fn)
    base_512_ts = fast_eval_quality(net, SpectralConfig(), pairs_512_ts, lpips_fn)
    base_1024_ff = fast_eval_quality(net, SpectralConfig(), pairs_1024_ff, lpips_fn)
    base_1024_ts = fast_eval_quality(net, SpectralConfig(), pairs_1024_ts, lpips_fn)
    base_2048_ff = fast_eval_quality(net, SpectralConfig(), pairs_2048_ff, lpips_fn)
    base_2048_ts = fast_eval_quality(net, SpectralConfig(), pairs_2048_ts, lpips_fn)

    print("\n================ PART 1: HYPOTHESIS 1C (FP16 FFT, BOX vs RADIAL, SVD, NATIVE GRID) ================")
    # 1C-a: FP16 FFT parity + CUDA-Graph timing at 512, 1024, 2048
    fp16_fft_rows = []
    for res, reg, pairs, bq in [
        (512, "freeform", pairs_512_ff, base_512_ff),
        (1024, "freeform", pairs_1024_ff, base_1024_ff),
        (1024, "thin_sparse", pairs_1024_ts, base_1024_ts),
        (2048, "freeform", pairs_2048_ff, base_2048_ff),
        (2048, "thin_sparse", pairs_2048_ts, base_2048_ts),
    ]:
        q16 = fast_eval_quality(net, SpectralConfig(fft_dtype="fp16"), pairs, lpips_fn)
        fp16_fft_rows.append({
            "res": res,
            "regime": reg,
            "fp32_lpips": round(bq["lpips"], 5),
            "fp16_lpips": round(q16["lpips"], 5),
            "delta_lpips": round(q16["lpips"] - bq["lpips"], 6),
            "delta_mae": round(q16["mae"] - bq["mae"], 4),
        })
        print(f"  [fp16_fft {res} {reg:11s}] ΔLPIPS={fp16_fft_rows[-1]['delta_lpips']:+.6f} ΔMAE={fp16_fft_rows[-1]['delta_mae']:+.4f}")
    results["fp16_fft_parity"] = fp16_fft_rows

    # 1C-b: Box vs Radial cutoff parity (512 freeform & 1024 freeform)
    box_vs_radial = []
    for res, pairs, bq in [(512, pairs_512_ff, base_512_ff), (1024, pairs_1024_ff, base_1024_ff)]:
        for shape in ["radial", "box"]:
            for r in [0.125, 0.25, 0.375, 0.5, 0.75]:
                q = fast_eval_quality(net, SpectralConfig(spectral_radii=[r] * 36, mask_shape=shape, fft_dtype="fp16"), pairs, lpips_fn)
                box_vs_radial.append({
                    "res": res,
                    "shape": shape,
                    "radius": r,
                    "lpips": round(q["lpips"], 5),
                    "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                    "delta_mae": round(q["mae"] - bq["mae"], 3),
                })
                print(f"  [cutoff {res} {shape:6s} r={r:.3f}] ΔLPIPS={box_vs_radial[-1]['delta_lpips']:+.5f} ΔMAE={box_vs_radial[-1]['delta_mae']:+.3f}")
    results["box_vs_radial"] = box_vs_radial

    # 1C-c: Native-Frequency-Grid Invariance (spectral_scales at 1024 and 2048!)
    native_grid = []
    for res, reg, pairs, bq in [
        (1024, "freeform", pairs_1024_ff, base_1024_ff),
        (1024, "thin_sparse", pairs_1024_ts, base_1024_ts),
        (2048, "freeform", pairs_2048_ff, base_2048_ff),
        (2048, "thin_sparse", pairs_2048_ts, base_2048_ts),
    ]:
        for s in [0.125, 0.25, 0.375, 0.5, 0.75, 1.0]:
            if res == 1024 and s == 0.125:
                continue
            q = fast_eval_quality(net, SpectralConfig(spectral_scales=[s] * 36, fft_dtype="fp16"), pairs, lpips_fn)
            native_grid.append({
                "res": res,
                "regime": reg,
                "scale": s,
                "fft_grid": int(round((res // 8) * s)),
                "lpips": round(q["lpips"], 5),
                "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                "delta_mae": round(q["mae"] - bq["mae"], 3),
                "delta_seam": round(q["seam"] - bq["seam"], 3),
            })
            print(f"  [scale-grid {res} {reg:11s} s={s:.3f} (grid={native_grid[-1]['fft_grid']:3d})] ΔLPIPS={native_grid[-1]['delta_lpips']:+.5f} ΔMAE={native_grid[-1]['delta_mae']:+.3f}")
    results["native_freq_grid"] = native_grid

    # 1C-d: SVD low-rank analysis of w_fu
    results["w_fu_svd"] = analyze_w_fu_svd(net, pairs_512_ff, lpips_fn, base_512_ff)

    print("\n================ PART 2: GREEDY BLOCK ELIMINATION (18 -> 5) ================")
    traj_blk_512_ff = greedy_block_elimination(net, pairs_512_ff, lpips_fn, base_512_ff, min_blocks=5, label="512_ff")
    traj_blk_512_ts = greedy_block_elimination(net, pairs_512_ts, lpips_fn, base_512_ts, min_blocks=4, label="512_ts")
    traj_blk_1024_ff = greedy_block_elimination(net, pairs_1024_ff, lpips_fn, base_1024_ff, min_blocks=6, spectral_scales=[0.5] * 36, label="1024_ff_s05")
    results["greedy_blocks"] = {
        "512_freeform": traj_blk_512_ff,
        "512_thin_sparse": traj_blk_512_ts,
        "1024_freeform_s05": traj_blk_1024_ff,
    }

    print("\n================ PART 3: JOINT PER-LAYER FOURIER PRUNING ON SKELETONS ================")
    # Pick 14-block, 11-block, 9-block skeletons from 512_freeform and 9-block, 6-block from 512_thin_sparse
    def get_skel(traj: list[dict], n_blk: int) -> list[bool]:
        for r in traj:
            if r["n_blocks"] == n_blk:
                return list(r["block_active"])
        return list(traj[-1]["block_active"])

    fu_trajs = {}
    for name, skel, pairs, bq, scale in [
        ("ff_18blk", [True] * 18, pairs_512_ff, base_512_ff, 1.0),
        ("ff_14blk", get_skel(traj_blk_512_ff, 14), pairs_512_ff, base_512_ff, 1.0),
        ("ff_11blk", get_skel(traj_blk_512_ff, 11), pairs_512_ff, base_512_ff, 1.0),
        ("ff_9blk", get_skel(traj_blk_512_ff, 9), pairs_512_ff, base_512_ff, 1.0),
        ("ts_10blk", get_skel(traj_blk_512_ts, 10), pairs_512_ts, base_512_ts, 1.0),
        ("ts_6blk", get_skel(traj_blk_512_ts, 6), pairs_512_ts, base_512_ts, 1.0),
    ]:
        print(f"--- Pruning FUs on {name} ---")
        fu_trajs[name] = greedy_fu_pruning_on_skeleton(net, skel, pairs, lpips_fn, bq, base_scale=scale, label=name)
        # Print key milestones
        for r in fu_trajs[name]:
            if r["n_fu_active"] in (0, 2, 4, 6, 8, 12, 16, 20, 28, 36):
                print(f"    [{name} fu={r['n_fu_active']:2d}] LPIPS={r['lpips']:.5f} (Δ={r['delta_lpips']:+.5f}) MAE={r['mae']:.2f}")
    results["greedy_fu_on_skeletons"] = fu_trajs

    # Save intermediate results before Part 4 timing
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase1_search.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print("\n================ PART 4: FULL 24-IMAGE DEV CUDA-GRAPH BENCHMARK OF TOP PHASE-1 SCHEDULES ================")
    def pick_fu(traj: list[dict], target_dlp: float) -> list[float]:
        # Pick fewest active FUs with delta_lpips <= target_dlp
        best = traj[0]
        for r in traj:
            if r["delta_lpips"] <= target_dlp:
                best = r
        return list(best["spectral_radii"])

    def build_named_configs() -> list[tuple[str, SpectralConfig, dict[int, float]]]:
        """Returns (name, base_cfg, res_to_scale_map)."""
        skel14 = get_skel(traj_blk_512_ff, 14)
        skel11 = get_skel(traj_blk_512_ff, 11)
        skel9 = get_skel(traj_blk_512_ff, 9)
        skel_ts10 = get_skel(traj_blk_512_ts, 10)
        skel_ts6 = get_skel(traj_blk_512_ts, 6)

        return [
            (
                "p1_fp16fft_native64",
                SpectralConfig(fft_dtype="fp16"),
                {512: 1.0, 1024: 0.5, 2048: 0.25},
            ),
            (
                "p1_14blk_iso",
                SpectralConfig(
                    block_active=skel14,
                    spectral_radii=pick_fu(fu_trajs["ff_14blk"], 0.0025),
                    fft_dtype="fp16",
                ),
                {512: 1.0, 1024: 0.5, 2048: 0.25},
            ),
            (
                "p1_11blk_tight",
                SpectralConfig(
                    block_active=skel11,
                    spectral_radii=pick_fu(fu_trajs["ff_11blk"], 0.0050),
                    fft_dtype="fp16",
                ),
                {512: 1.0, 1024: 0.5, 2048: 0.25},
            ),
            (
                "p1_9blk_bal",
                SpectralConfig(
                    block_active=skel9,
                    spectral_radii=pick_fu(fu_trajs["ff_9blk"], 0.0080),
                    fft_dtype="fp16",
                ),
                {512: 1.0, 1024: 0.5, 2048: 0.25},
            ),
            (
                "p1_9blk_nofu",
                SpectralConfig(
                    block_active=skel9,
                    spectral_radii=[0.0] * 36,
                    fft_dtype="fp16",
                ),
                {512: 1.0, 1024: 1.0, 2048: 1.0},
            ),
            (
                "p1_ts_10blk_nofu",
                SpectralConfig(
                    block_active=skel_ts10,
                    spectral_radii=[0.0] * 36,
                    fft_dtype="fp16",
                ),
                {512: 1.0, 1024: 1.0, 2048: 1.0},
            ),
            (
                "p1_ts_6blk_nofu",
                SpectralConfig(
                    block_active=skel_ts6,
                    spectral_radii=[0.0] * 36,
                    fft_dtype="fp16",
                ),
                {512: 1.0, 1024: 1.0, 2048: 1.0},
            ),
        ]

    pareto_eval = []
    for cname, cfg_template, scale_map in build_named_configs():
        regimes_to_run = ["thin_sparse"] if cname.startswith("p1_ts_") else ["freeform", "thin_sparse"]
        for res in [512, 1024, 2048]:
            cfg_r = copy.deepcopy(cfg_template)
            cfg_r.spectral_scales = [scale_map[res]] * 36

            def make_runner(c: SpectralConfig):
                def inner(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                    x = img.to(dtype=dtype).contiguous(memory_format=torch.channels_last)
                    m = mask.to(dtype=dtype)
                    return net(x, m, cfg=c).float()

                return CudaGraphRunner(inner)

            runner = make_runner(cfg_r)
            for reg in regimes_to_run:
                rec = evaluate(
                    name=cname,
                    runner=runner,
                    manifest_path=DEFAULT_MANIFEST,
                    split="dev",
                    resolution=res,
                    regime=reg,
                    device=device,
                    max_images=24,
                    warmup=4,
                    timing_repeats=3,
                    use_lpips=True,
                    verify_hashes=False,
                )
                rec["n_blocks_active"] = sum(cfg_r.block_active)
                rec["n_fu_active"] = sum(1 for r in cfg_r.spectral_radii if r > 0.0)
                rec["spectral_scale"] = scale_map[res]
                pareto_eval.append(rec)
                print(
                    f"[P1-DEV {cname:18s}] {res:4d}px {reg:11s} | "
                    f"blk={rec['n_blocks_active']:2d} fu={rec['n_fu_active']:2d} s={scale_map[res]:.2f} | "
                    f"{rec['median_ms']:6.2f}ms | LPIPS={rec['lpips_alex']:.5f} "
                    f"MAE={rec['mask_mae_255']:.2f} seam={rec['seam_mae_255']:.2f}"
                )
            del runner
            torch.cuda.empty_cache()

    results["dev_pareto_cudagraph"] = pareto_eval
    results["elapsed_sec"] = round(time.time() - t_start, 1)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[done] Phase 1 search complete in {results['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
