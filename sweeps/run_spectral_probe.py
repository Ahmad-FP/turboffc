"""Unattended Phase-1 X-Ray Probe for Pretrained Big-LaMa.

Runs automatically with ZERO manual intervention (~3-6 min on 1x L4/L40S):
  1. Per-stage GPU latency breakdown (Encoder | Spatial 3x3 | 1x1 Proj | FourierUnit | Decoder)
     at 512, 1024, and 2048.
  2. Single-layer FourierUnit drop sensitivity across all 36 FFC layers.
  3. Single-block skip sensitivity across all 18 FFCResnetBlocks.
  4. Global 2D Fourier cutoff radius sweep (r in [0.0..1.0]) and spectral scale sweep
     (scale in [0.25..1.0]) on both `freeform` and `thin_sparse` dev splits.

Writes `results/spectral_sensitivity.json` for `plot_results.py` and Agent 1 analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WEIGHTS,
    RESULTS_DIR,
    evaluate,
)
from lama_arch import SpectralConfig, load_folded_big_lama  # noqa: E402


@torch.inference_mode()
def profile_stages(weights_path: Path, device: torch.device, resolutions: list[int]) -> dict[str, Any]:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    net = load_folded_big_lama(weights_path, device=device, dtype=dtype, channels_last=(device.type == "cuda"))
    out: dict[str, Any] = {}

    for res in resolutions:
        img = torch.rand((1, 3, res, res), device=device, dtype=dtype)
        mask = (torch.rand((1, 1, res, res), device=device) > 0.85).to(dtype)
        if device.type == "cuda":
            img = img.contiguous(memory_format=torch.channels_last)

        def timed(fn, reps: int = 10) -> float:
            for _ in range(3):
                _ = fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(reps):
                    _ = fn()
                e.record()
                e.synchronize()
                return float(s.elapsed_time(e)) / reps
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = fn()
            return (time.perf_counter() - t0) * 1000.0 / reps

        # Encoder
        x_in = torch.cat([img * (1.0 - mask), mask], dim=1)
        if device.type == "cuda":
            x_in = x_in.contiguous(memory_format=torch.channels_last)

        def run_enc():
            x = F.relu_(net.down0(x_in))
            x = F.relu_(net.down1(x))
            x = F.relu_(net.down2(x))
            return F.relu_(net.down3(x))

        t_enc = timed(run_enc)
        enc_out = run_enc()
        x_l = enc_out[:, :128].contiguous()
        x_g = enc_out[:, 128:].contiguous()

        # Benchmark ONE FFC layer broken down into spatial 3x3 vs 1x1 vs FourierUnit
        layer0 = net.blocks[0].conv1
        t_spatial_1 = timed(lambda: (layer0.conv_l_both(x_l), layer0.convg2l(x_g)))

        xg_nhwc = x_g.permute(0, 2, 3, 1)
        t_st1_1 = timed(lambda: F.relu_(F.linear(xg_nhwc, layer0.w_st1, layer0.b_st1)))
        x1 = F.relu_(F.linear(xg_nhwc, layer0.w_st1, layer0.b_st1)).permute(0, 3, 1, 2).contiguous()
        cfg_full = SpectralConfig()
        t_fu_1 = timed(lambda: layer0._run_fourier_unit(x1, cfg_full, None))
        st_in = x1.permute(0, 2, 3, 1)
        t_st2_1 = timed(lambda: F.linear(st_in, layer0.w_st2))

        # Decoder
        def run_dec():
            x = torch.cat([x_l, x_g], dim=1)
            x = F.relu_(net.up0(x))
            x = F.relu_(net.up1(x))
            x = F.relu_(net.up2(x))
            return torch.sigmoid(net.out_conv(x))

        t_dec = timed(run_dec)
        total_est = t_enc + 36 * (t_spatial_1 + t_st1_1 + t_fu_1 + t_st2_1) + t_dec
        out[str(res)] = {
            "encoder_ms": round(t_enc, 3),
            "spatial_3x3_36layers_ms": round(36 * t_spatial_1, 3),
            "proj_1x1_36layers_ms": round(36 * (t_st1_1 + t_st2_1), 3),
            "fourier_unit_36layers_ms": round(36 * t_fu_1, 3),
            "decoder_ms": round(t_dec, 3),
            "sum_ms": round(total_est, 3),
            "fourier_share_pct": round(100.0 * 36 * t_fu_1 / max(total_est, 1e-6), 1),
            "spatial_share_pct": round(100.0 * 36 * t_spatial_1 / max(total_est, 1e-6), 1),
        }
        print(f"[stage-profile {res}px] {json.dumps(out[str(res)])}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Unattended Big-LaMa spectral-depth X-ray probe.")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--resolution", type=int, default=512, help="Probe resolution for sensitivity map")
    ap.add_argument("--regime", default="freeform", choices=["freeform", "thin_sparse"])
    ap.add_argument("--max-images", type=int, default=12, help="Dev subset size for fast probe")
    ap.add_argument("--no-lpips", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    stage_res = [512, 1024, 2048] if device.type == "cuda" else [512]
    stage_profile = profile_stages(args.weights, device, stage_res)

    net = load_folded_big_lama(args.weights, device=device, dtype=dtype, channels_last=(device.type == "cuda"))

    def run_cfg(cfg: SpectralConfig, tag: str) -> dict[str, Any]:
        def fn(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            x = img.to(dtype=dtype)
            m = mask.to(dtype=dtype)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            return net(x, m, cfg=cfg).float()

        return evaluate(
            name=tag,
            runner=fn,
            manifest_path=args.manifest,
            split="dev",
            resolution=args.resolution,
            regime=args.regime,
            device=device,
            max_images=args.max_images,
            warmup=2,
            timing_repeats=2,
            use_lpips=not args.no_lpips,
            verify_hashes=False,
        )

    base = run_cfg(SpectralConfig(), "probe_base")
    base_lpips = base["lpips_alex"] if base["lpips_alex"] is not None else 0.0
    print(f"[base] {args.resolution}px {args.regime}: {base['median_ms']:.2f}ms LPIPS={base['lpips_alex']} MAE={base['mask_mae_255']:.2f}")

    # 1. Global radius sweep
    radius_rows = []
    for r in [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0]:
        rec = run_cfg(SpectralConfig(spectral_radii=[r] * 36), f"radius_{r}")
        dlp = (rec["lpips_alex"] - base_lpips) if rec["lpips_alex"] is not None else 0.0
        row = {
            "radius": r,
            "median_ms": rec["median_ms"],
            "lpips_alex": rec["lpips_alex"],
            "delta_lpips": round(dlp, 5),
            "delta_mae": round(rec["mask_mae_255"] - base["mask_mae_255"], 3),
        }
        radius_rows.append(row)
        print(f"  [radius={r:5.3f}] {row['median_ms']:6.2f}ms | ΔLPIPS={row['delta_lpips']:+.5f} | ΔMAE={row['delta_mae']:+.3f}")

    # 2. Global spectral spatial scale sweep
    scale_rows = []
    for s in [0.25, 0.375, 0.5, 0.75, 1.0]:
        rec = run_cfg(SpectralConfig(spectral_scales=[s] * 36), f"scale_{s}")
        dlp = (rec["lpips_alex"] - base_lpips) if rec["lpips_alex"] is not None else 0.0
        row = {
            "scale": s,
            "median_ms": rec["median_ms"],
            "lpips_alex": rec["lpips_alex"],
            "delta_lpips": round(dlp, 5),
            "delta_mae": round(rec["mask_mae_255"] - base["mask_mae_255"], 3),
        }
        scale_rows.append(row)
        print(f"  [scale ={s:5.3f}] {row['median_ms']:6.2f}ms | ΔLPIPS={row['delta_lpips']:+.5f} | ΔMAE={row['delta_mae']:+.3f}")

    # 3. Single-layer FourierUnit drop sensitivity (36 layers)
    layer_rows = []
    for li in range(36):
        radii = [1.0] * 36
        radii[li] = 0.0
        rec = run_cfg(SpectralConfig(spectral_radii=radii), f"drop_fu_{li}")
        dlp = (rec["lpips_alex"] - base_lpips) if rec["lpips_alex"] is not None else 0.0
        layer_rows.append(
            {
                "layer_idx": li,
                "block_idx": li // 2,
                "conv_slot": (li % 2) + 1,
                "delta_lpips": round(dlp, 5),
                "delta_mae": round(rec["mask_mae_255"] - base["mask_mae_255"], 3),
            }
        )
    ranked_fu = sorted(layer_rows, key=lambda x: x["delta_lpips"])
    print("[top-10 most redundant FourierUnits]:", [(r["layer_idx"], r["delta_lpips"]) for r in ranked_fu[:10]])

    # 4. Single-block skip sensitivity (18 blocks)
    block_rows = []
    for bi in range(18):
        active = [True] * 18
        active[bi] = False
        rec = run_cfg(SpectralConfig(block_active=active), f"drop_blk_{bi}")
        dlp = (rec["lpips_alex"] - base_lpips) if rec["lpips_alex"] is not None else 0.0
        block_rows.append(
            {
                "block_idx": bi,
                "delta_lpips": round(dlp, 5),
                "delta_mae": round(rec["mask_mae_255"] - base["mask_mae_255"], 3),
            }
        )
    ranked_blk = sorted(block_rows, key=lambda x: x["delta_lpips"])
    print("[top-8 most redundant FFCResnetBlocks]:", [(r["block_idx"], r["delta_lpips"]) for r in ranked_blk[:8]])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "spectral_sensitivity.json"
    out_path.write_text(
        json.dumps(
            {
                "probe_resolution": args.resolution,
                "probe_regime": args.regime,
                "n_images": args.max_images,
                "stage_profile": stage_profile,
                "baseline": base,
                "global_radius_sweep": radius_rows,
                "global_scale_sweep": scale_rows,
                "single_layer_fu_drop": layer_rows,
                "single_block_drop": block_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[ok] wrote {out_path}")


if __name__ == "__main__":
    main()
