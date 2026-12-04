"""Phase 3 Unattended Multi-Scale Detail Transfer & Active-Tile Pareto Sweep (Strict Dev Split).

Explores 100+ training-free high-resolution combinations on `dev` across 512, 1024, 2048
(`freeform` and `thin_sparse`) in one unattended GPU run:
  Part 1: Coarse-to-fine ablation on 1024 & 2048 (cov_tau, dilate, coarse size S in
          [384, 512, 640, 768, 1024], backbone schedules from Phase 1+2).
  Part 2: High-frequency restoration & seam-crushing ablation:
          - Boundary-Harmonic seam correction (`strength`, `decay_px`)
          - RETHINED-style GPU Patch-Attention HR Detail Transfer (`hf_gain`, `patch_hr`,
            `spatial_weight`, `topk_soft`)
          Isolates exact ΔLPIPS, Δseam_mae_255, ΔMAE, and latency overhead (ms).
  Part 3: Native-resolution & half-res Active-Tile Batched Inpainting sweep
          (`tile_size`, `halo`, backbone schedule) for `thin_sparse` (and `freeform`).
  Part 4: Full 24-image `dev` L2-flushed CUDA-Event benchmark of the top unified
          mask-adaptive candidates (`iso_quality`, `balanced`, `ultra_fast`) across
          ALL 6 (resolution x regime) cells!

Writes structured JSON to `results/phase3_multiscale.json`.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WEIGHTS,
    RESULTS_DIR,
    _load_image_tensor,
    _load_mask_tensor,
    compute_mask_and_seam_metrics,
    evaluate,
)
from lama_arch import CudaGraphRunner, FoldedBigLama, SpectralConfig, load_folded_big_lama  # noqa: E402
from multiscale_detail import (  # noqa: E402
    active_tile_inpaint,
    boundary_seam_blend,
    downsample_masked_image,
    estimate_mask_profile,
    patch_hf_detail_transfer,
)
from turboffc_kernels import make_turboffc_hook  # noqa: E402


def load_dev_pairs(
    manifest_path: Path, resolution: int, regime: str, device: torch.device, max_images: int = 12
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["splits"]["dev"][:max_images]
    out = []
    for item in entries:
        meta = item["files"][str(resolution)]
        out.append(
            (
                item["id"],
                _load_image_tensor(ROOT / meta["image"]).to(device),
                _load_mask_tensor(ROOT / meta[f"{regime}_mask"]).to(device),
            )
        )
    return out


@torch.inference_mode()
def quick_eval(
    runner: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]],
    lpips_fn: Any,
    warmup: int = 2,
) -> dict[str, float]:
    # Warmup
    _, w_img, w_m = pairs[0]
    for _ in range(warmup):
        _ = runner(w_img, w_m)
    torch.cuda.synchronize()

    lats, lps, maes, seams, blotches = [], [], [], [], []
    for _, img, mask in pairs:
        # Flush L2 before timing
        torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=img.device).zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        pred = runner(img, mask)
        e.record()
        e.synchronize()
        lats.append(float(s.elapsed_time(e)))

        pred_c = pred.float().clamp(0.0, 1.0)
        comp = img.float() * (1.0 - mask.float()) + pred_c * mask.float()
        lps.append(float(lpips_fn(comp * 2.0 - 1.0, img.float() * 2.0 - 1.0).mean().item()))
        mm = compute_mask_and_seam_metrics(comp, img, mask)
        maes.append(mm["mask_mae"])
        seams.append(mm["seam_mae"])
        blotches.append(mm["blotch_pct"])

    return {
        "median_ms": round(float(np.median(lats)), 2),
        "lpips": round(float(np.mean(lps)), 5),
        "mae": round(float(np.mean(maes)), 2),
        "seam": round(float(np.mean(seams)), 2),
        "blotch": round(float(np.mean(blotches)), 2),
    }


def make_cg_net_runner(net: FoldedBigLama, cfg: SpectralConfig, dtype: torch.dtype = torch.float16) -> CudaGraphRunner:
    def inner(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = img.to(dtype=dtype).contiguous(memory_format=torch.channels_last)
        m = mask.to(dtype=dtype)
        return net(x, m, cfg=cfg).float()

    return CudaGraphRunner(inner)


def make_direct_batch_runner(net: FoldedBigLama, cfg: SpectralConfig, dtype: torch.dtype = torch.float16):
    @torch.inference_mode()
    def fn(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = img.to(dtype=dtype).contiguous(memory_format=torch.channels_last)
        m = mask.to(dtype=dtype)
        return net(x, m, cfg=cfg).float()

    return fn


def make_multiscale_runner(
    cg_runner: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    coarse_size: int,
    cov_tau: float = 0.25,
    dilate_coarse: int = 0,
    seam_strength: float = 0.85,
    seam_decay_px: float = 24.0,
    hf_gain: float = 0.0,
    patch_hr: int = 16,
    stride_hr: int = 8,
    match_grid: int = 256,
    spatial_weight: float = 0.15,
    topk_soft: int = 1,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    @torch.inference_mode()
    def run(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _, _, h, w = img.shape
        if h <= coarse_size and w <= coarse_size:
            return cg_runner(img, mask)
        img_c, mask_c = downsample_masked_image(img, mask, coarse_size, cov_tau=cov_tau, dilate_coarse_px=dilate_coarse)
        pred_c = cg_runner(img_c, mask_c).float().clamp(0.0, 1.0)
        # Upsample coarse composite (known outside, pred inside) cleanly via bicubic
        comp_c = img_c * (1.0 - mask_c) + pred_c * mask_c
        pred_hr = F.interpolate(comp_c, size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        if seam_strength > 0.0:
            pred_hr = boundary_seam_blend(img, mask, pred_hr, levels=4, decay_px=seam_decay_px, strength=seam_strength)
        if hf_gain > 0.0:
            pred_hr = patch_hf_detail_transfer(
                img,
                mask,
                pred_hr,
                coarse_size=coarse_size,
                patch_hr=patch_hr,
                stride_hr=stride_hr,
                match_grid=match_grid,
                spatial_weight=spatial_weight,
                hf_gain=hf_gain,
                topk_soft=topk_soft,
            )
        return pred_hr

    return run


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.float16
    import lpips  # type: ignore

    lpips_fn = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    net = load_folded_big_lama(DEFAULT_WEIGHTS, device=device, dtype=dtype, channels_last=True)

    p1 = json.loads((RESULTS_DIR / "phase1_search.json").read_text())

    def get_skel(traj: list[dict], n_blk: int) -> list[bool]:
        for r in traj:
            if r["n_blocks"] == n_blk:
                return list(r["block_active"])
        return list(traj[-1]["block_active"])

    def pick_fu(traj: list[dict], target_dlp: float) -> list[float]:
        best = traj[0]
        for r in traj:
            if r["delta_lpips"] <= target_dlp:
                best = r
        return list(best["spectral_radii"])

    skel14 = get_skel(p1["greedy_blocks"]["512_freeform"], 14)
    skel11 = get_skel(p1["greedy_blocks"]["512_freeform"], 11)
    skel9 = get_skel(p1["greedy_blocks"]["512_freeform"], 9)
    skel_ts6 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 6)
    skel_ts8 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 8)
    skel_ts4 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 4)

    fu_14 = pick_fu(p1["greedy_fu_on_skeletons"]["ff_14blk"], 0.0020)
    fu_11 = pick_fu(p1["greedy_fu_on_skeletons"]["ff_11blk"], 0.0045)
    fu_9 = pick_fu(p1["greedy_fu_on_skeletons"]["ff_9blk"], 0.0065)

    turbo_box = make_turboffc_hook(mask_shape="box")

    cfgs = {
        "full18_r05": SpectralConfig(block_active=[True] * 18, spectral_radii=[0.5] * 36, custom_fu_fn=turbo_box),
        "full18_r1": SpectralConfig(block_active=[True] * 18, spectral_radii=[1.0] * 36, custom_fu_fn=turbo_box),
        "b14_iso": SpectralConfig(block_active=skel14, spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_14], custom_fu_fn=turbo_box),
        "b11_tight": SpectralConfig(block_active=skel11, spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_11], custom_fu_fn=turbo_box),
        "b9_bal": SpectralConfig(block_active=skel9, spectral_radii=[0.25 if r > 0 else 0.0 for r in fu_9], custom_fu_fn=turbo_box),
        "ts8_nofu": SpectralConfig(block_active=skel_ts8, spectral_radii=[0.0] * 36),
        "ts6_nofu": SpectralConfig(block_active=skel_ts6, spectral_radii=[0.0] * 36),
        "ts4_nofu": SpectralConfig(block_active=skel_ts4, spectral_radii=[0.0] * 36),
    }

    cg_runners = {k: make_cg_net_runner(net, v, dtype) for k, v in cfgs.items()}
    batch_runners = {k: make_direct_batch_runner(net, v, dtype) for k, v in cfgs.items()}

    # Load 12-image fast search sets
    p_512_ff = load_dev_pairs(DEFAULT_MANIFEST, 512, "freeform", device, 12)
    p_512_ts = load_dev_pairs(DEFAULT_MANIFEST, 512, "thin_sparse", device, 12)
    p_1024_ff = load_dev_pairs(DEFAULT_MANIFEST, 1024, "freeform", device, 12)
    p_1024_ts = load_dev_pairs(DEFAULT_MANIFEST, 1024, "thin_sparse", device, 12)
    p_2048_ff = load_dev_pairs(DEFAULT_MANIFEST, 2048, "freeform", device, 10)
    p_2048_ts = load_dev_pairs(DEFAULT_MANIFEST, 2048, "thin_sparse", device, 10)

    # Check mask-router separation on all 24 dev images!
    print("\n================ PART 0: MASK ROUTER SEPARATION CHECK ================")
    router_stats = {}
    for res in [512, 1024, 2048]:
        for reg in ["freeform", "thin_sparse"]:
            ps = load_dev_pairs(DEFAULT_MANIFEST, res, reg, device, 24)
            profs = [estimate_mask_profile(m) for _, _, m in ps]
            covs = [x[0] for x in profs]
            thicks = [x[1] for x in profs]
            router_stats[f"{res}_{reg}"] = {
                "cov_min": round(min(covs), 4),
                "cov_max": round(max(covs), 4),
                "thick_min": round(min(thicks), 4),
                "thick_max": round(max(thicks), 4),
                "thick_mean": round(float(np.mean(thicks)), 4),
            }
            print(f"  [router {res:4d} {reg:11s}] {router_stats[f'{res}_{reg}']}")

    results: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(device),
        "router_stats": router_stats,
    }

    # Reference dev baseline metrics (from Phase 0 on 12/10 subset via full18 exact check or known dev values)
    base_1024_ff = quick_eval(make_cg_net_runner(net, SpectralConfig(), dtype), p_1024_ff, lpips_fn)
    base_1024_ts = quick_eval(make_cg_net_runner(net, SpectralConfig(), dtype), p_1024_ts, lpips_fn)
    base_2048_ff = quick_eval(make_cg_net_runner(net, SpectralConfig(), dtype), p_2048_ff, lpips_fn)
    base_2048_ts = quick_eval(make_cg_net_runner(net, SpectralConfig(), dtype), p_2048_ts, lpips_fn)
    base_512_ff = quick_eval(make_cg_net_runner(net, SpectralConfig(), dtype), p_512_ff, lpips_fn)
    base_512_ts = quick_eval(make_cg_net_runner(net, SpectralConfig(), dtype), p_512_ts, lpips_fn)
    results["subset_baselines"] = {
        "512_ff": base_512_ff, "512_ts": base_512_ts,
        "1024_ff": base_1024_ff, "1024_ts": base_1024_ts,
        "2048_ff": base_2048_ff, "2048_ts": base_2048_ts,
    }
    print(f"[SUBSET BASES] {json.dumps(results['subset_baselines'])}")

    print("\n================ PART 1: COARSE-TO-FINE + SEAM + PATCHMATCH ABLATION (1024 & 2048 FREEFORM) ================")
    ms_rows = []
    # 1A: Downsampling tau & coarse_size sweep at 1024 & 2048 freeform
    for res, pairs, bq in [(1024, p_1024_ff, base_1024_ff), (2048, p_2048_ff, base_2048_ff)]:
        coarse_list = [512, 640, 768] if res == 1024 else [512, 640, 768, 1024]
        for s_c in coarse_list:
            for bname in ["full18_r05", "b14_iso", "b11_tight", "b9_bal"]:
                if s_c >= 768 and bname == "full18_r05":
                    continue
                for tau in ([0.25] if bname != "b14_iso" else [0.10, 0.25, 0.50]):
                    r_fn = make_multiscale_runner(
                        cg_runners[bname], coarse_size=s_c, cov_tau=tau, seam_strength=0.0, hf_gain=0.0
                    )
                    q = quick_eval(r_fn, pairs, lpips_fn)
                    row = {
                        "stage": "coarse_only",
                        "res": res,
                        "regime": "freeform",
                        "coarse_size": s_c,
                        "backbone": bname,
                        "tau": tau,
                        "seam_strength": 0.0,
                        "hf_gain": 0.0,
                        **q,
                        "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                        "speedup": round(bq["median_ms"] / max(q["median_ms"], 1e-6), 2),
                    }
                    ms_rows.append(row)
                    print(
                        f"  [MS {res} S={s_c:4d} {bname:10s} tau={tau:.2f}] "
                        f"{q['median_ms']:6.2f}ms (x{row['speedup']:5.2f}) | "
                        f"LPIPS={q['lpips']:.5f} (Δ={row['delta_lpips']:+.5f}) MAE={q['mae']:.2f} seam={q['seam']:.2f}"
                    )

    # 1B: Seam Blending + PatchMatch HR Detail Transfer ablation on best coarse operating points
    print("\n================ PART 2: SEAM BLENDING & PATCHMATCH HR DETAIL TRANSFER ================")
    for res, pairs, bq, s_list in [
        (1024, p_1024_ff, base_1024_ff, [(512, "full18_r1"), (512, "b14_iso"), (512, "b11_tight"), (640, "full18_r05"), (640, "b14_iso"), (768, "b11_tight")]),
        (2048, p_2048_ff, base_2048_ff, [(512, "full18_r1"), (512, "b14_iso"), (640, "full18_r05"), (768, "full18_r05"), (768, "b14_iso"), (1024, "b14_iso")]),
    ]:
        for s_c, bname in s_list:
            # First test seam blending strengths
            for s_str, s_dec in [(0.5, 16.0), (0.85, 24.0), (1.0, 24.0), (1.0, 40.0)]:
                r_fn = make_multiscale_runner(
                    cg_runners[bname], coarse_size=s_c, cov_tau=0.25, seam_strength=s_str, seam_decay_px=s_dec, hf_gain=0.0
                )
                q = quick_eval(r_fn, pairs, lpips_fn)
                row = {
                    "stage": "seam_only",
                    "res": res,
                    "regime": "freeform",
                    "coarse_size": s_c,
                    "backbone": bname,
                    "seam_strength": s_str,
                    "seam_decay_px": s_dec,
                    "hf_gain": 0.0,
                    **q,
                    "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                    "speedup": round(bq["median_ms"] / max(q["median_ms"], 1e-6), 2),
                }
                ms_rows.append(row)
                print(
                    f"  [SEAM {res} S={s_c:4d} {bname:10s} str={s_str:.2f} dec={s_dec:2.0f}] "
                    f"{q['median_ms']:6.2f}ms (x{row['speedup']:5.2f}) | "
                    f"ΔLPIPS={row['delta_lpips']:+.5f} MAE={q['mae']:.2f} seam={q['seam']:.2f}"
                )

            # Now test PatchMatch HR Detail Transfer on top of seam blending!
            p_hr = 16 if res == 1024 else 24
            st_hr = 8 if res == 1024 else 12
            m_grid = 256
            for hf_g, sw, topk in [
                (0.40, 0.15, 1),
                (0.70, 0.15, 1),
                (1.00, 0.15, 1),
                (0.70, 0.35, 1),
                (0.85, 0.20, 3),
            ]:
                r_fn = make_multiscale_runner(
                    cg_runners[bname],
                    coarse_size=s_c,
                    cov_tau=0.25,
                    seam_strength=0.85,
                    seam_decay_px=24.0,
                    hf_gain=hf_g,
                    patch_hr=p_hr,
                    stride_hr=st_hr,
                    match_grid=m_grid,
                    spatial_weight=sw,
                    topk_soft=topk,
                )
                q = quick_eval(r_fn, pairs, lpips_fn)
                row = {
                    "stage": "seam_plus_patch_hf",
                    "res": res,
                    "regime": "freeform",
                    "coarse_size": s_c,
                    "backbone": bname,
                    "seam_strength": 0.85,
                    "hf_gain": hf_g,
                    "spatial_weight": sw,
                    "topk_soft": topk,
                    **q,
                    "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                    "speedup": round(bq["median_ms"] / max(q["median_ms"], 1e-6), 2),
                }
                ms_rows.append(row)
                print(
                    f"  [HF   {res} S={s_c:4d} {bname:10s} g={hf_g:.2f} sw={sw:.2f} k={topk}] "
                    f"{q['median_ms']:6.2f}ms (x{row['speedup']:5.2f}) | "
                    f"ΔLPIPS={row['delta_lpips']:+.5f} MAE={q['mae']:.2f} seam={q['seam']:.2f}"
                )

    results["multiscale_ablations"] = ms_rows

    print("\n================ PART 3: ACTIVE-TILE BATCHED & MULTI-SCALE FOR THIN_SPARSE (512, 1024, 2048) ================")
    tile_rows = []
    # Native active-tile batching on 512, 1024, 2048 thin_sparse!
    tile_specs = [
        (512, p_512_ts, base_512_ts, [(128, 24, "ts6_nofu"), (128, 24, "ts4_nofu"), (160, 24, "ts6_nofu"), (192, 32, "ts6_nofu")]),
        (1024, p_1024_ts, base_1024_ts, [(160, 24, "ts6_nofu"), (192, 32, "ts6_nofu"), (192, 32, "ts4_nofu"), (256, 32, "ts6_nofu"), (256, 32, "ts8_nofu"), (256, 32, "b11_tight")]),
        (2048, p_2048_ts, base_2048_ts, [(256, 32, "ts6_nofu"), (256, 48, "ts6_nofu"), (320, 48, "ts6_nofu"), (256, 32, "ts4_nofu")]),
    ]
    for res, pairs, bq, specs in tile_specs:
        for tsz, halo, bname in specs:
            br = batch_runners[bname]

            def make_tr(r=br, ts=tsz, ha=halo):
                return lambda img, msk: active_tile_inpaint(img, msk, r, tile_size=ts, halo=ha, max_batch=16)

            q = quick_eval(make_tr(), pairs, lpips_fn)
            row = {
                "method": "native_active_tiles",
                "res": res,
                "regime": "thin_sparse",
                "tile_size": tsz,
                "halo": halo,
                "backbone": bname,
                **q,
                "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                "speedup": round(bq["median_ms"] / max(q["median_ms"], 1e-6), 2),
            }
            tile_rows.append(row)
            print(
                f"  [TILE {res:4d} ts T={tsz:3d} H={halo:2d} {bname:10s}] "
                f"{q['median_ms']:6.2f}ms (x{row['speedup']:5.2f}) | "
                f"ΔLPIPS={row['delta_lpips']:+.5f} MAE={q['mae']:.2f} seam={q['seam']:.2f}"
            )

        # Also test half-res active-tile batching + seam blend on 2048 thin_sparse & coarse-to-fine on 1024/2048 thin_sparse!
        if res >= 1024:
            for s_c, bname, tau in [(512, "ts6_nofu", 0.15), (640, "ts6_nofu", 0.15), (768, "ts6_nofu", 0.15)]:
                r_fn = make_multiscale_runner(
                    cg_runners[bname], coarse_size=s_c, cov_tau=tau, seam_strength=0.85, seam_decay_px=16.0, hf_gain=0.50
                )
                q = quick_eval(r_fn, pairs, lpips_fn)
                row = {
                    "method": "multiscale_ts",
                    "res": res,
                    "regime": "thin_sparse",
                    "coarse_size": s_c,
                    "backbone": bname,
                    "tau": tau,
                    **q,
                    "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                    "speedup": round(bq["median_ms"] / max(q["median_ms"], 1e-6), 2),
                }
                tile_rows.append(row)
                print(
                    f"  [MS-TS {res:4d} S={s_c:3d} {bname:10s}] "
                    f"{q['median_ms']:6.2f}ms (x{row['speedup']:5.2f}) | "
                    f"ΔLPIPS={row['delta_lpips']:+.5f} MAE={q['mae']:.2f} seam={q['seam']:.2f}"
                )

        if res == 2048:
            # Half-res (1024px) active-tile batching -> upsample to 2048 + seam blend + PatchMatch HF!
            for tsz, halo, bname, hf_g in [
                (192, 32, "ts6_nofu", 0.0),
                (192, 32, "ts6_nofu", 0.50),
                (256, 32, "ts6_nofu", 0.0),
                (256, 32, "ts6_nofu", 0.50),
            ]:
                br = batch_runners[bname]

                def make_half_tile(r=br, ts=tsz, ha=halo, g=hf_g):
                    @torch.inference_mode()
                    def fn(img: torch.Tensor, msk: torch.Tensor) -> torch.Tensor:
                        img_c, msk_c = downsample_masked_image(img, msk, 1024, cov_tau=0.15)
                        pred_c = active_tile_inpaint(img_c, msk_c, r, tile_size=ts, halo=ha, max_batch=16)
                        pred_hr = F.interpolate(pred_c, size=(2048, 2048), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                        pred_hr = boundary_seam_blend(img, msk, pred_hr, levels=4, decay_px=20.0, strength=0.85)
                        if g > 0.0:
                            pred_hr = patch_hf_detail_transfer(img, msk, pred_hr, coarse_size=1024, patch_hr=16, stride_hr=8, match_grid=256, hf_gain=g)
                        return pred_hr

                    return fn

                q = quick_eval(make_half_tile(), pairs, lpips_fn)
                row = {
                    "method": "halfres_active_tiles_2k",
                    "res": 2048,
                    "regime": "thin_sparse",
                    "tile_size": tsz,
                    "halo": halo,
                    "backbone": bname,
                    "hf_gain": hf_g,
                    **q,
                    "delta_lpips": round(q["lpips"] - bq["lpips"], 5),
                    "speedup": round(bq["median_ms"] / max(q["median_ms"], 1e-6), 2),
                }
                tile_rows.append(row)
                print(
                    f"  [HALF-TILE 2048 T={tsz:3d} H={halo:2d} {bname:10s} hf={hf_g:.2f}] "
                    f"{q['median_ms']:6.2f}ms (x{row['speedup']:5.2f}) | "
                    f"ΔLPIPS={row['delta_lpips']:+.5f} MAE={q['mae']:.2f} seam={q['seam']:.2f}"
                )

    # Also test 512px freeform coarse=384 + seam blend vs native 512 pruned!
    print("\n================ PART 4: 512px FREEFORM NATIVE vs 384-COARSE ABLATION ================")
    r512_rows = []
    for bname in ["full18_r05", "b14_iso", "b11_tight", "b9_bal"]:
        q = quick_eval(cg_runners[bname], p_512_ff, lpips_fn)
        r512_rows.append({"method": "native_512", "backbone": bname, **q, "delta_lpips": round(q["lpips"] - base_512_ff["lpips"], 5), "speedup": round(base_512_ff["median_ms"] / max(q["median_ms"], 1e-6), 2)})
        print(f"  [512 NATIVE {bname:10s}] {q['median_ms']:6.2f}ms (x{r512_rows[-1]['speedup']:5.2f}) | ΔLPIPS={r512_rows[-1]['delta_lpips']:+.5f} MAE={q['mae']:.2f}")
    for s_c in [384, 320]:
        for bname in ["full18_r05", "b14_iso", "b11_tight"]:
            r_fn = make_multiscale_runner(cg_runners[bname], coarse_size=s_c, cov_tau=0.25, seam_strength=0.85, seam_decay_px=12.0, hf_gain=0.0)
            q = quick_eval(r_fn, p_512_ff, lpips_fn)
            r512_rows.append({"method": f"coarse_{s_c}", "backbone": bname, **q, "delta_lpips": round(q["lpips"] - base_512_ff["lpips"], 5), "speedup": round(base_512_ff["median_ms"] / max(q["median_ms"], 1e-6), 2)})
            print(f"  [512 S={s_c:3d}  {bname:10s}] {q['median_ms']:6.2f}ms (x{r512_rows[-1]['speedup']:5.2f}) | ΔLPIPS={r512_rows[-1]['delta_lpips']:+.5f} MAE={q['mae']:.2f}")

    results["tile_and_thin_sparse"] = tile_rows
    results["res512_freeform_ablations"] = r512_rows
    results["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = RESULTS_DIR / "phase3_multiscale.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[done] Phase 3 sweep complete in {results['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
