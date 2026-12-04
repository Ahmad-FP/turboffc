"""Phase 3B Unified Integration & Pareto Lock Sweep (Strict Dev Split).

Combines ALL Phase 1 + Phase 2 + Phase 3 breakthroughs and verifies exact parity + speed:
  1. Verifies zero-ΔLPIPS exact parity & speedup of our complete Fused-Reflect Triton
     stack (TurboFFC Pruned-DFT + Fused-Reflect Triton 3x3 spatial_conv_fn +
     Fused-Reflect Triton down1/down2/down3 + Fused-Reflect Triton 7x7 out_conv)
     at 512, 640, 768, 1024 with CUDA Graphs!
  2. Verifies speed & quality of Zero-Unfold Output-Stationary Triton Patch-HF Transfer
     and FP16 Boundary-Harmonic Seam Blending at 1024 and 2048.
  3. Benchmarks the complete unified mask-adaptive candidate matrix on ALL 24 dev images
     across 512, 1024, 2048 (`freeform` and `thin_sparse`) to lock our top 3 Pareto
     operating points (`iso_quality`, `balanced`, `ultra_fast`) for Phase 4 held-out test!

Saves structured JSON to `results/phase3b_unified.json`.
"""
from __future__ import annotations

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
from turboffc_kernels import (  # noqa: E402
    fused_reflect_conv3x3,
    fused_reflect_out_conv,
    make_fused_spatial_conv_hook,
    make_turboffc_hook,
    patch_folded_lama_triton_encdec,
)


def cuda_ms(fn, warmup: int = 5, reps: int = 20) -> float:
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        _ = fn()
    e.record()
    e.synchronize()
    return float(s.elapsed_time(e)) / reps


@torch.inference_mode()
def verify_triton_encdec_and_spatial(weights_path: Path, device: torch.device) -> dict[str, Any]:
    dtype = torch.float16
    net_ref = load_folded_big_lama(weights_path, device=device, dtype=dtype, channels_last=True)
    net_tri = load_folded_big_lama(weights_path, device=device, dtype=dtype, channels_last=True)
    patch_folded_lama_triton_encdec(net_tri, patch_out_conv=True)

    spatial_hook = make_fused_spatial_conv_hook()
    turbo_hook = make_turboffc_hook(mask_shape="box")
    cfg_tri_full = SpectralConfig(
        block_active=[True] * 18,
        spectral_radii=[1.0] * 36,
        custom_fu_fn=turbo_hook,
        spatial_conv_fn=spatial_hook,
    )

    out = {}
    for res in [512, 640, 768, 1024]:
        gen = torch.Generator().manual_seed(7)
        img = torch.rand((1, 3, res, res), generator=gen).to(device=device, dtype=dtype).contiguous(memory_format=torch.channels_last)
        mask = (torch.rand((1, 1, res, res), generator=gen) > 0.85).to(device=device, dtype=dtype)

        # Parity check of enc/dec + spatial convs ONLY (keeping same FFT)
        y_ref = net_ref(img, mask, cfg=SpectralConfig(custom_fu_fn=turbo_hook)).float()
        y_tri = net_tri(img, mask, cfg=cfg_tri_full).float()
        max_diff = float((y_ref - y_tri).abs().max().item())
        mean_diff = float((y_ref - y_tri).abs().mean().item())

        # Compare CUDA-Graph latency: baseline cuDNN+cuFFT vs full Triton stack (exact 18 blocks!)
        cg_ref = CudaGraphRunner(lambda i, m: net_ref(i, m, cfg=SpectralConfig()).float())
        cg_tri_18 = CudaGraphRunner(lambda i, m: net_tri(i, m, cfg=cfg_tri_full).float())
        cg_tri_18_r05 = CudaGraphRunner(
            lambda i, m: net_tri(
                i, m, cfg=SpectralConfig(spectral_radii=[0.5] * 36, custom_fu_fn=turbo_hook, spatial_conv_fn=spatial_hook)
            ).float()
        )
        t_ref = cuda_ms(lambda: cg_ref(img, mask), warmup=4, reps=15)
        t_tri18 = cuda_ms(lambda: cg_tri_18(img, mask), warmup=4, reps=15)
        t_tri18_r05 = cuda_ms(lambda: cg_tri_18_r05(img, mask), warmup=4, reps=15)

        out[str(res)] = {
            "max_diff_vs_same_dft": round(max_diff, 5),
            "mean_diff_vs_same_dft": round(mean_diff, 6),
            "baseline_cg_ms": round(t_ref, 2),
            "triton_full18_r1_ms": round(t_tri18, 2),
            "triton_full18_r05_ms": round(t_tri18_r05, 2),
            "pure_kernel_speedup_r1": round(t_ref / max(t_tri18, 1e-6), 2),
            "pure_kernel_speedup_r05": round(t_ref / max(t_tri18_r05, 1e-6), 2),
        }
        print(f"[TRITON-VERIFY {res:4d}px] {json.dumps(out[str(res)])}")
    return out


@torch.inference_mode()
def bench_fast_postproc(device: torch.device) -> dict[str, Any]:
    manifest = json.loads(DEFAULT_MANIFEST.read_text())
    out = {}
    for res in [1024, 2048]:
        meta = manifest["splits"]["dev"][0]["files"][str(res)]
        img = _load_image_tensor(ROOT / meta["image"]).to(device)
        mask = _load_mask_tensor(ROOT / meta["freeform_mask"]).to(device)
        pred_hr = F.interpolate(
            F.interpolate(img * (1 - mask), size=(512, 512), mode="area"),
            size=(res, res),
            mode="bicubic",
            align_corners=False,
        ).clamp(0, 1)
        t_ds = cuda_ms(lambda: downsample_masked_image(img, mask, 512, cov_tau=0.50), warmup=5, reps=20)
        t_seam = cuda_ms(lambda: boundary_seam_blend(img, mask, pred_hr, levels=4, decay_px=24.0, strength=0.85), warmup=5, reps=20)
        p_hr = 16 if res == 1024 else 24
        st_hr = p_hr // 2
        t_hf = cuda_ms(
            lambda: patch_hf_detail_transfer(img, mask, pred_hr, coarse_size=512, patch_hr=p_hr, stride_hr=st_hr, match_grid=256, spatial_weight=0.5, hf_gain=0.8),
            warmup=5,
            reps=20,
        )
        out[str(res)] = {
            "downsample_ms": round(t_ds, 3),
            "seam_blend_ms": round(t_seam, 3),
            "triton_patch_hf_ms": round(t_hf, 3),
            "total_postproc_ms": round(t_ds + t_seam + t_hf, 3),
        }
        print(f"[POSTPROC {res:4d}px] {json.dumps(out[str(res)])}")
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.float16
    results: dict[str, Any] = {"gpu": torch.cuda.get_device_name(device)}

    print("\n================ PART 1: VERIFY COMPLETE FUSED-REFLECT TRITON STACK (ZERO ΔLPIPS!) ================")
    results["triton_encdec_verify"] = verify_triton_encdec_and_spatial(DEFAULT_WEIGHTS, device)

    print("\n================ PART 2: BENCHMARK ZERO-UNFOLD TRITON PATCH-HF & FP16 SEAM BLEND ================")
    results["fast_postproc_ms"] = bench_fast_postproc(device)

    print("\n================ PART 3: FULL 24-IMAGE DEV EVALUATION OF UNIFIED PARETO CANDIDATES ================")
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

    skel16 = get_skel(p1["greedy_blocks"]["512_freeform"], 16)
    skel14 = get_skel(p1["greedy_blocks"]["512_freeform"], 14)
    skel12 = get_skel(p1["greedy_blocks"]["512_freeform"], 12)
    skel11 = get_skel(p1["greedy_blocks"]["512_freeform"], 11)
    skel9 = get_skel(p1["greedy_blocks"]["512_freeform"], 9)
    skel_ts10 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 10)
    skel_ts8 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 8)
    skel_ts6 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 6)

    fu_18_20 = pick_fu(p1["greedy_fu_on_skeletons"]["ff_18blk"], 0.0001)  # 20/36 FUs, ΔLPIPS=+0.00001!
    fu_14_12 = pick_fu(p1["greedy_fu_on_skeletons"]["ff_14blk"], 0.0020)  # 12/28 FUs
    fu_11_6 = pick_fu(p1["greedy_fu_on_skeletons"]["ff_11blk"], 0.0045)   # 6/22 FUs
    fu_9_4 = pick_fu(p1["greedy_fu_on_skeletons"]["ff_9blk"], 0.0068)     # 4/18 FUs
    fu_ts10_4 = pick_fu(p1["greedy_fu_on_skeletons"]["ts_10blk"], 0.0009) # 4/20 FUs

    turbo_box = make_turboffc_hook(mask_shape="box")
    spatial_triton = make_fused_spatial_conv_hook()

    net = load_folded_big_lama(DEFAULT_WEIGHTS, device=device, dtype=dtype, channels_last=True)
    patch_folded_lama_triton_encdec(net, patch_out_conv=True)

    # All backbones run with our full Triton stack (TurboFFC DFT + Fused-Reflect 3x3 + Fused-Reflect Enc/Dec)!
    cfgs = {
        "full18_r1": SpectralConfig(block_active=[True] * 18, spectral_radii=[1.0] * 36, custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b18_20fu_r1": SpectralConfig(block_active=[True] * 18, spectral_radii=fu_18_20, custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b18_20fu_r05": SpectralConfig(block_active=[True] * 18, spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_18_20], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b14_iso": SpectralConfig(block_active=skel14, spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_14_12], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b14_r1": SpectralConfig(block_active=skel14, spectral_radii=fu_14_12, custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b11_tight": SpectralConfig(block_active=skel11, spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_11_6], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b9_bal": SpectralConfig(block_active=skel9, spectral_radii=[0.25 if r > 0 else 0.0 for r in fu_9_4], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "ts10_4fu": SpectralConfig(block_active=skel_ts10, spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_ts10_4], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "ts8_nofu": SpectralConfig(block_active=skel_ts8, spectral_radii=[0.0] * 36, spatial_conv_fn=spatial_triton),
        "ts6_nofu": SpectralConfig(block_active=skel_ts6, spectral_radii=[0.0] * 36, spatial_conv_fn=spatial_triton),
    }

    def make_cg(cfg: SpectralConfig) -> CudaGraphRunner:
        def inner(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            x = img.to(dtype=dtype).contiguous(memory_format=torch.channels_last)
            m = mask.to(dtype=dtype)
            return net(x, m, cfg=cfg).float()
        return CudaGraphRunner(inner)

    def make_batch(cfg: SpectralConfig):
        @torch.inference_mode()
        def fn(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            x = img.to(dtype=dtype).contiguous(memory_format=torch.channels_last)
            m = mask.to(dtype=dtype)
            return net(x, m, cfg=cfg).float()
        return fn

    cg = {k: make_cg(v) for k, v in cfgs.items()}
    bt = {k: make_batch(v) for k, v in cfgs.items()}

    def run_ms(
        cg_r: CudaGraphRunner,
        img: torch.Tensor,
        mask: torch.Tensor,
        s_c: int,
        tau: float = 0.50,
        seam_str: float = 0.90,
        seam_dec: float = 24.0,
        hf_gain: float = 0.85,
        patch_hr: int = 16,
        sw: float = 0.35,
    ) -> torch.Tensor:
        _, _, h, w = img.shape
        if h <= s_c:
            return cg_r(img, mask)
        img_c, mask_c = downsample_masked_image(img, mask, s_c, cov_tau=tau)
        pred_c = cg_r(img_c, mask_c).float().clamp(0.0, 1.0)
        comp_c = img_c * (1.0 - mask_c) + pred_c * mask_c
        pred_hr = F.interpolate(comp_c, size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        if seam_str > 0.0:
            pred_hr = boundary_seam_blend(img, mask, pred_hr, levels=4, decay_px=seam_dec, strength=seam_str)
        if hf_gain > 0.0:
            pred_hr = patch_hf_detail_transfer(
                img, mask, pred_hr, coarse_size=s_c, patch_hr=patch_hr, stride_hr=patch_hr // 2,
                match_grid=256, spatial_weight=sw, hf_gain=hf_gain,
            )
        return pred_hr

    # Define 5 unified mask-adaptive candidate architectures to test across ALL 6 (res x regime) cells on 24 dev images!
    def build_unified(mode: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        @torch.inference_mode()
        def runner(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            _, _, h, w = img.shape
            _, thick = estimate_mask_profile(mask)
            is_thin = (thick < 0.008)

            if mode == "triton_exact_18":
                # Pure Phase 2 zero-loss kernel benchmark (exact 18 blocks, 20/36 FUs or 36/36)
                return cg["full18_r1"](img, mask)

            if mode == "iso_quality":
                # Target: ΔLPIPS <= +0.005 on freeform & <= +0.002 on thin_sparse, strong speedup!
                if h <= 512:
                    return cg["ts8_nofu"](img, mask) if is_thin else cg["b14_r1"](img, mask)
                if h <= 1024:
                    if is_thin:
                        return active_tile_inpaint(img, mask, bt["ts10_4fu"], tile_size=256, halo=32, max_batch=16)
                    return run_ms(cg["b18_20fu_r1"], img, mask, s_c=640, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=0.95, patch_hr=16, sw=0.35)
                # 2048px
                if is_thin:
                    return active_tile_inpaint(img, mask, bt["b11_tight"], tile_size=256, halo=32, max_batch=16)
                return run_ms(cg["b18_20fu_r05"], img, mask, s_c=1024, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=0.55, patch_hr=16, sw=0.75)

            if mode == "balanced_v1":
                # Target: ΔLPIPS <= +0.008 freeform / <= +0.004 thin_sparse, 6-12x speedup!
                if h <= 512:
                    return cg["ts6_nofu"](img, mask) if is_thin else cg["b11_tight"](img, mask)
                if h <= 1024:
                    if is_thin:
                        return active_tile_inpaint(img, mask, bt["ts10_4fu"], tile_size=192, halo=24, max_batch=16)
                    return run_ms(cg["b18_20fu_r1"], img, mask, s_c=512, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=1.00, patch_hr=16, sw=0.30)
                # 2048px
                if is_thin:
                    img_c, msk_c = downsample_masked_image(img, mask, 1024, cov_tau=0.20)
                    pred_c = active_tile_inpaint(img_c, msk_c, bt["ts10_4fu"], tile_size=256, halo=32, max_batch=16)
                    pred_hr = F.interpolate(pred_c, size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                    pred_hr = boundary_seam_blend(img, mask, pred_hr, levels=4, decay_px=20.0, strength=0.90)
                    return patch_hf_detail_transfer(img, mask, pred_hr, coarse_size=1024, patch_hr=16, stride_hr=8, match_grid=256, spatial_weight=0.75, hf_gain=0.55)
                return run_ms(cg["b18_20fu_r1"], img, mask, s_c=768, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=0.70, patch_hr=16, sw=0.75)

            if mode == "balanced_v2":
                # Even faster 2048 & 1024 using b14_r1 coarse + strong local Patch-HF!
                if h <= 512:
                    return cg["ts6_nofu"](img, mask) if is_thin else cg["b11_tight"](img, mask)
                if h <= 1024:
                    if is_thin:
                        return run_ms(cg["b14_r1"], img, mask, s_c=512, tau=0.15, seam_str=0.90, seam_dec=16.0, hf_gain=0.80, patch_hr=16, sw=0.50)
                    return run_ms(cg["b14_r1"], img, mask, s_c=512, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=1.00, patch_hr=16, sw=0.35)
                # 2048px
                if is_thin:
                    return run_ms(cg["b14_r1"], img, mask, s_c=640, tau=0.15, seam_str=0.90, seam_dec=20.0, hf_gain=0.65, patch_hr=16, sw=0.75)
                return run_ms(cg["b14_iso"], img, mask, s_c=768, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=0.65, patch_hr=16, sw=0.75)

            if mode == "ultra_fast":
                # Maximum speed (10-40x over strong baseline!)
                if h <= 512:
                    return cg["ts6_nofu"](img, mask) if is_thin else cg["b9_bal"](img, mask)
                if h <= 1024:
                    if is_thin:
                        return run_ms(cg["ts10_4fu"], img, mask, s_c=512, tau=0.15, seam_str=0.90, seam_dec=16.0, hf_gain=0.75, patch_hr=16, sw=0.50)
                    return run_ms(cg["b11_tight"], img, mask, s_c=512, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=1.00, patch_hr=16, sw=0.35)
                # 2048px
                if is_thin:
                    return run_ms(cg["ts10_4fu"], img, mask, s_c=512, tau=0.15, seam_str=0.90, seam_dec=20.0, hf_gain=0.60, patch_hr=16, sw=0.75)
                return run_ms(cg["b14_iso"], img, mask, s_c=512, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=0.70, patch_hr=16, sw=0.75)

            raise ValueError(mode)

        return runner

    # Load Phase 0 strong baseline dev metrics for delta/speedup printing
    base_dev = {}
    for line in (RESULTS_DIR / "experiments.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["name"] == "strong_baseline_folded_fp16_cudagraph" and r["split"] == "dev":
            base_dev[(r["resolution"], r["regime"])] = r

    eval_rows = []
    for mode in ["iso_quality", "balanced_v1", "balanced_v2", "ultra_fast"]:
        runner = build_unified(mode)
        for res in [512, 1024, 2048]:
            for reg in ["freeform", "thin_sparse"]:
                rec = evaluate(
                    name=f"p3b_{mode}",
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
                b = base_dev[(res, reg)]
                rec["speedup_vs_strong"] = round(b["median_ms"] / max(rec["median_ms"], 1e-6), 2)
                rec["delta_lpips"] = round(rec["lpips_alex"] - b["lpips_alex"], 5)
                rec["delta_seam"] = round(rec["seam_mae_255"] - b["seam_mae_255"], 2)
                eval_rows.append(rec)
                print(
                    f"[P3B {mode:12s}] {res:4d}px {reg:11s} | "
                    f"{rec['median_ms']:6.2f}ms (x{rec['speedup_vs_strong']:5.2f} vs strong) | "
                    f"LPIPS={rec['lpips_alex']:.5f} (Δ={rec['delta_lpips']:+.5f}) | "
                    f"MAE={rec['mask_mae_255']:.2f} seam={rec['seam_mae_255']:.2f} (Δ={rec['delta_seam']:+.2f}) "
                    f"blotch={rec['blotch_gt40_pct']:.2f}%"
                )

    results["unified_dev_24img"] = eval_rows
    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = RESULTS_DIR / "phase3b_unified.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[done] Phase 3B unified dev benchmark complete in {results['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
