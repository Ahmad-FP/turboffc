"""Phase 3C: Exact Component Ablation & Final Dev Lock (24 dev images, before touching test).

1. Prints exact Phase-1 discovered block/FU schedules for standalone embedding in candidate.py.
2. Runs clean additive component ablation on dev (512, 1024, 2048 x freeform, thin_sparse):
   - Step 0: strong_baseline_folded_fp16_cg (from Phase 0)
   - Step 1: + Phase 2 Fused Triton Kernels ONLY (18 blk, 36 FU, zero pruning, zero multi-scale)
   - Step 2: + Phase 1 Spectral-Depth Block & FU Pruning (native res)
   - Step 3: + Phase 3 Multi-Scale Partial-Conv Coarse (no seam, no Patch-HF)
   - Step 4: + Phase 3 Boundary-Harmonic Seam Blend (no Patch-HF)
   - Step 5: + Phase 3 Zero-Unfold Triton Patch-HF Detail Transfer (+ Mask-Adaptive Router)
3. Verifies exact safety margins of the 3 final Pareto tiers (`iso`, `balanced`, `ultrafast`)
   strictly on 24 dev images before Phase 4 held-out test.

Saves `results/phase3c_dev_ablation.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import DEFAULT_MANIFEST, DEFAULT_WEIGHTS, RESULTS_DIR, evaluate  # noqa: E402
from lama_arch import CudaGraphRunner, SpectralConfig, load_folded_big_lama  # noqa: E402
from multiscale_detail import (  # noqa: E402
    active_tile_inpaint,
    boundary_seam_blend,
    downsample_masked_image,
    estimate_mask_profile,
    patch_hf_detail_transfer,
)
from turboffc_kernels import (  # noqa: E402
    make_fused_spatial_conv_hook,
    make_turboffc_hook,
    patch_folded_lama_triton_encdec,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.float16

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

    schedules = {
        "skel14": get_skel(p1["greedy_blocks"]["512_freeform"], 14),
        "skel11": get_skel(p1["greedy_blocks"]["512_freeform"], 11),
        "skel9": get_skel(p1["greedy_blocks"]["512_freeform"], 9),
        "skel_ts10": get_skel(p1["greedy_blocks"]["512_thin_sparse"], 10),
        "skel_ts6": get_skel(p1["greedy_blocks"]["512_thin_sparse"], 6),
        "fu_18_20": pick_fu(p1["greedy_fu_on_skeletons"]["ff_18blk"], 0.0001),
        "fu_14_12": pick_fu(p1["greedy_fu_on_skeletons"]["ff_14blk"], 0.0020),
        "fu_11_6": pick_fu(p1["greedy_fu_on_skeletons"]["ff_11blk"], 0.0045),
        "fu_9_4": pick_fu(p1["greedy_fu_on_skeletons"]["ff_9blk"], 0.0068),
        "fu_ts10_4": pick_fu(p1["greedy_fu_on_skeletons"]["ts_10blk"], 0.0009),
    }
    print("=== DISCOVERED SCHEDULES ===")
    for k, v in schedules.items():
        if isinstance(v[0], bool):
            idx = [i for i, b in enumerate(v) if b]
            print(f"  {k:10s} ({len(idx):2d}/18): active_blocks={idx}")
        else:
            idx = [i for i, r in enumerate(v) if r > 0]
            print(f"  {k:10s} ({len(idx):2d}/36): active_fu_layers={idx}")

    base_dev = {}
    for line in (RESULTS_DIR / "experiments.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["name"] == "strong_baseline_folded_fp16_cudagraph" and r["split"] == "dev":
            base_dev[(r["resolution"], r["regime"])] = r

    net = load_folded_big_lama(DEFAULT_WEIGHTS, device=device, dtype=dtype, channels_last=True)
    patch_folded_lama_triton_encdec(net, patch_out_conv=True)
    turbo_box = make_turboffc_hook(mask_shape="box")
    spatial_triton = make_fused_spatial_conv_hook()

    cfgs = {
        "full18_r1": SpectralConfig(block_active=[True] * 18, spectral_radii=[1.0] * 36, custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b18_20fu_r1": SpectralConfig(block_active=[True] * 18, spectral_radii=schedules["fu_18_20"], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b14_r1": SpectralConfig(block_active=schedules["skel14"], spectral_radii=schedules["fu_14_12"], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b11_tight": SpectralConfig(block_active=schedules["skel11"], spectral_radii=[0.5 if r > 0 else 0.0 for r in schedules["fu_11_6"]], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "b9_bal": SpectralConfig(block_active=schedules["skel9"], spectral_radii=[0.25 if r > 0 else 0.0 for r in schedules["fu_9_4"]], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "ts10_4fu": SpectralConfig(block_active=schedules["skel_ts10"], spectral_radii=[0.5 if r > 0 else 0.0 for r in schedules["fu_ts10_4"]], custom_fu_fn=turbo_box, spatial_conv_fn=spatial_triton),
        "ts6_nofu": SpectralConfig(block_active=schedules["skel_ts6"], spectral_radii=[0.0] * 36, spatial_conv_fn=spatial_triton),
    }

    def make_cg(cfg: SpectralConfig) -> CudaGraphRunner:
        def inner(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return net(img.to(dtype=dtype).contiguous(memory_format=torch.channels_last), mask.to(dtype=dtype), cfg=cfg).float()
        return CudaGraphRunner(inner)

    def make_bt(cfg: SpectralConfig):
        @torch.inference_mode()
        def fn(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return net(img.to(dtype=dtype).contiguous(memory_format=torch.channels_last), mask.to(dtype=dtype), cfg=cfg).float()
        return fn

    cg = {k: make_cg(v) for k, v in cfgs.items()}
    bt = {k: make_bt(v) for k, v in cfgs.items()}

    def run_ms(cg_r, img, mask, s_c, tau=0.50, seam_str=1.0, seam_dec=24.0, hf_gain=0.85, patch_hr=16, sw=0.35):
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

    ablation_rows = []
    def eval_one(tag: str, runner, res: int, reg: str):
        rec = evaluate(
            name=tag, runner=runner, manifest_path=DEFAULT_MANIFEST, split="dev",
            resolution=res, regime=reg, device=device, max_images=24, warmup=4, timing_repeats=3,
            use_lpips=True, verify_hashes=False,
        )
        b = base_dev[(res, reg)]
        rec["speedup_vs_strong"] = round(b["median_ms"] / max(rec["median_ms"], 1e-6), 2)
        rec["delta_lpips"] = round(rec["lpips_alex"] - b["lpips_alex"], 5)
        rec["delta_seam"] = round(rec["seam_mae_255"] - b["seam_mae_255"], 2)
        ablation_rows.append(rec)
        print(
            f"[{tag:30s}] {res:4d}px {reg:11s} | {rec['median_ms']:6.2f}ms (x{rec['speedup_vs_strong']:5.2f}) | "
            f"LPIPS={rec['lpips_alex']:.5f} (Δ={rec['delta_lpips']:+.5f}) MAE={rec['mask_mae_255']:.2f} "
            f"seam={rec['seam_mae_255']:.2f} (Δ={rec['delta_seam']:+.2f})"
        )

    print("\n=== ADDITIVE COMPONENT ABLATION ON DEV (24 images) ===")
    # Pure Phase 2 Triton kernels (zero pruning, zero multi-scale!)
    for res in [512, 1024, 2048]:
        eval_one("abl_1_triton_exact_18blk", cg["full18_r1"], res, "freeform")
    eval_one("abl_1_triton_exact_18blk", cg["full18_r1"], 1024, "thin_sparse")

    # + Phase 1 Spectral-Depth Pruning (b18_20fu_r1: 20/36 FUs, 0 blocks dropped; and b14_r1: 14 blk, 12 FU)
    eval_one("abl_2a_p1_20fu_triton", cg["b18_20fu_r1"], 512, "freeform")
    eval_one("abl_2a_p1_20fu_triton", cg["b18_20fu_r1"], 1024, "freeform")
    eval_one("abl_2a_p1_20fu_triton", cg["b18_20fu_r1"], 2048, "freeform")
    eval_one("abl_2b_p1_14blk_triton", cg["b14_r1"], 512, "freeform")
    eval_one("abl_2b_p1_14blk_triton", cg["b14_r1"], 1024, "freeform")

    # + Phase 3 Multi-scale steps at 1024 freeform (S=512 b18_20fu_r1) and 2048 freeform (S=768 b18_20fu_r1)
    eval_one("abl_3_ms_coarse_only", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 512, 0.50, 0.0, 24.0, 0.0), 1024, "freeform")
    eval_one("abl_4_ms_plus_seam", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 512, 0.50, 1.0, 24.0, 0.0), 1024, "freeform")
    eval_one("abl_5_ms_seam_patchhf", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 512, 0.50, 1.0, 24.0, 1.00, 16, 0.30), 1024, "freeform")

    eval_one("abl_3_ms_coarse_only", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 768, 0.50, 0.0, 24.0, 0.0), 2048, "freeform")
    eval_one("abl_4_ms_plus_seam", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 768, 0.50, 1.0, 24.0, 0.0), 2048, "freeform")
    eval_one("abl_5_ms_seam_patchhf", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 768, 0.50, 1.0, 24.0, 0.70, 16, 0.75), 2048, "freeform")

    print("\n=== CHECKING REFINED OPERATING POINTS FOR ISO & BALANCED LOCK ===")
    # 1024 freeform: test S=576 b18_20fu_r1 & S=768 b18_20fu_r1 (for iso <=+0.005!) & S=512 full18_r1 tau=0.25
    eval_one("lock_1024ff_S512_full18_t25", lambda i, m: run_ms(cg["full18_r1"], i, m, 512, 0.25, 1.0, 24.0, 1.00, 16, 0.30), 1024, "freeform")
    eval_one("lock_1024ff_S576_20fu", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 576, 0.50, 1.0, 24.0, 0.95, 16, 0.35), 1024, "freeform")
    eval_one("lock_1024ff_S768_20fu_iso", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 768, 0.50, 1.0, 24.0, 0.75, 16, 0.50), 1024, "freeform")
    # 1024 thin_sparse: Active tiles with b11_tight (iso!)
    eval_one("lock_1024ts_tile256_b11_iso", lambda i, m: active_tile_inpaint(i, m, bt["b11_tight"], tile_size=256, halo=32, max_batch=16), 1024, "thin_sparse")
    # 2048 freeform: S=1024 b18_20fu_r1 (iso <=+0.005!)
    eval_one("lock_2048ff_S1024_20fu_iso", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 1024, 0.50, 1.0, 24.0, 0.50, 16, 0.75), 2048, "freeform")
    # 2048 thin_sparse: S=640 b18_20fu_r1 (balanced, huge margin under +0.005!)
    eval_one("lock_2048ts_S640_20fu_bal", lambda i, m: run_ms(cg["b18_20fu_r1"], i, m, 640, 0.15, 0.90, 20.0, 0.65, 16, 0.75), 2048, "thin_sparse")
    eval_one("lock_2048ts_S768_b14_bal", lambda i, m: run_ms(cg["b14_r1"], i, m, 768, 0.15, 0.90, 20.0, 0.65, 16, 0.75), 2048, "thin_sparse")

    out_path = RESULTS_DIR / "phase3c_dev_ablation.json"
    out_path.write_text(
        json.dumps(
            {
                "schedules": schedules,
                "ablation_and_lock": ablation_rows,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\n[done] Phase 3C dev ablation & lock complete in {round(time.time() - t0, 1)}s -> {out_path}")


if __name__ == "__main__":
    main()
