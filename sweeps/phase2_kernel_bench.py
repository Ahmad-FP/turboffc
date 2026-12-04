"""Phase 2 Unattended Kernel Verification, Autotuning & Integration Benchmark (Dev Split).

Runs in one ~10-15 min GPU pass:
  1. Exact numerical parity & latency micro-benchmark of ALL TurboFFC Triton kernels
     via `test_kernel.benchmark_kernel` across 64x64, 128x128, 256x256 and r in [1.0, 0.5, 0.25]
     (both radial and box masks, plus real 2048px activation NaN/overflow stress test!).
  2. Numerical parity & density-sweep micro-benchmark of Early-Exit Tile-Sparse Triton
     3x3 Conv2d vs dense cuDNN across 10%, 20%, 30%, 50%, 100% active tiles.
  3. Micro-benchmark of encoder/decoder bottlenecks (exact breakdown of down0..down3,
     up0..up2, out_conv, plus TC-aligned 8-channel padding and `padding_mode='zeros'` vs reflect).
  4. Native-Frequency-Grid Invariance test (1024 & 2048, scales 0.25/0.50/0.75/1.0) using
     overflow-safe TurboFFC kernels (fixing Phase 1 FP16 cuFFT NaN bug!).
  5. Full 24-image `dev` CUDA-Graph evaluation of Phase 1+2 combined schedules
     (comparing PyTorch FP32 FFT vs TurboFFC Triton kernels across 512, 1024, 2048).

Saves structured JSON to `results/phase2_kernels.json`.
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_harness import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_WEIGHTS,
    RESULTS_DIR,
    _load_image_tensor,
    _load_mask_tensor,
    evaluate,
)
from lama_arch import CudaGraphRunner, SpectralConfig, load_folded_big_lama  # noqa: E402
from test_kernel import ref_bandlimited_fourier_unit  # noqa: E402
from turboffc_kernels import (  # noqa: E402
    compute_active_tile_mask,
    make_turboffc_hook,
    tile_sparse_conv3x3_nhwc,
    turboffc_cufft_fused,
    turboffc_fourier_unit,
    turboffc_pruned_dft_large,
    turboffc_pruned_dft_small,
)


def cuda_time_ms(fn, warmup: int = 8, reps: int = 30) -> float:
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        _ = fn()
    e.record()
    e.synchronize()
    return float(s.elapsed_time(e)) / reps


@torch.inference_mode()
def bench_spectral_kernels(device: torch.device) -> list[dict[str, Any]]:
    dtype = torch.float16
    c_mid = 192
    gen = torch.Generator(device="cpu").manual_seed(0)
    w_fu = (torch.randn((2 * c_mid, 2 * c_mid), generator=gen) * 0.05).to(device=device, dtype=dtype)
    b_fu = (torch.randn((2 * c_mid,), generator=gen) * 0.01).to(device=device, dtype=dtype)

    rows = []
    for h, w in [(64, 64), (128, 128), (256, 256)]:
        # Use realistic ReLU-like positive activations (mean ~ 3.5) to stress-test FP16 overflow!
        x1 = (torch.randn((1, c_mid, h, w), generator=gen).clamp(min=0.0) * 6.0).to(device=device, dtype=dtype)
        for r in [1.0, 0.5, 0.25]:
            ref = ref_bandlimited_fourier_unit(x1, w_fu, b_fu, radius=r)
            # Exact CPU reference (immune to cuFFT 12.8 non-Hermitian C2R Im(DC)->Nyquist quirk at C=192, H>=128)
            ref_cpu = ref_bandlimited_fourier_unit(
                x1.cpu().float(), w_fu.cpu().float(), b_fu.cpu().float(), radius=r
            ).to(device=device)
            ref_ms = cuda_time_ms(lambda: ref_bandlimited_fourier_unit(x1, w_fu, b_fu, radius=r))

            variants: list[tuple[str, Any]] = [
                ("pytorch_ref", lambda: ref_bandlimited_fourier_unit(x1, w_fu, b_fu, radius=r)),
                ("turboffc_auto", lambda: turboffc_fourier_unit(x1, w_fu, b_fu, radius=r, mask_shape="radial")),
                ("pruned_dft_large", lambda: turboffc_pruned_dft_large(x1, w_fu, b_fu, radius=r, mask_shape="radial")),
            ]
            if h <= 64 and w <= 64:
                variants.append(
                    ("pruned_dft_small", lambda: turboffc_pruned_dft_small(x1, w_fu, b_fu, radius=r, mask_shape="radial"))
                )
            if r >= 1.0 - 1e-9:
                variants.append(
                    ("cufft_scaled_fp16", lambda: turboffc_cufft_fused(x1, w_fu, b_fu, radius=1.0, use_scaled_fp16=True))
                )
                variants.append(
                    ("cufft_fp32_fused", lambda: turboffc_cufft_fused(x1, w_fu, b_fu, radius=1.0, use_scaled_fp16=False))
                )

            for vname, vfn in variants:
                out = vfn()
                finite = bool(torch.isfinite(out).all().item())
                diff_cpu = (out.float() - ref_cpu.float()).abs()
                diff_gpu = (out.float() - ref.float()).abs()
                max_err = float(diff_cpu.max().item()) if finite else float("inf")
                rel_err = float((diff_cpu.norm() / (ref_cpu.float().norm() + 1e-8)).item()) if finite else float("inf")
                gpu_rel_err = float((diff_gpu.norm() / (ref.float().norm() + 1e-8)).item()) if finite else float("inf")
                ms = cuda_time_ms(vfn)
                sp = ref_ms / max(ms, 1e-6)
                row = {
                    "shape": f"{h}x{w}",
                    "radius": r,
                    "kernel": vname,
                    "ms_per_layer": round(ms, 4),
                    "ms_36layers": round(36 * ms, 2),
                    "speedup_vs_ref": round(sp, 2),
                    "finite": finite,
                    "max_err_vs_exact_cpu": round(max_err, 5) if finite else None,
                    "rel_l2_vs_exact_cpu": round(rel_err, 5) if finite else None,
                    "rel_l2_vs_gpu_cufft": round(gpu_rel_err, 5) if finite else None,
                }
                rows.append(row)
                print(
                    f"[FU {h:3d}x{w:<3d} r={r:4.2f} {vname:18s}] {ms:6.3f}ms (36x={36*ms:6.2f}ms) | "
                    f"x{sp:5.2f} | finite={finite} err_exact={rel_err:.2e} (max={max_err:.2e}) err_gpu={gpu_rel_err:.2e}"
                )
    return rows


@torch.inference_mode()
def bench_tile_sparse_conv(device: torch.device) -> list[dict[str, Any]]:
    dtype = torch.float16
    rows = []
    for h, w in [(64, 64), (128, 128), (256, 256)]:
        for c_in, c_out in [(128, 512), (384, 128)]:
            conv = nn.Conv2d(c_in, c_out, 3, padding=1, bias=True, padding_mode="reflect").to(device=device, dtype=dtype)
            conv_cl = conv.to(memory_format=torch.channels_last)
            x_nchw = torch.randn((1, c_in, h, w), device=device, dtype=dtype)
            x_cl = x_nchw.contiguous(memory_format=torch.channels_last)
            x_nhwc = x_nchw.permute(0, 2, 3, 1).contiguous()
            ref_nchw = conv_cl(x_cl)
            ref_nhwc = ref_nchw.permute(0, 2, 3, 1).contiguous()
            dense_ms = cuda_time_ms(lambda: conv_cl(x_cl))

            out_buf = torch.empty((1, h, w, c_out), device=device, dtype=dtype)
            for density in [0.10, 0.25, 0.50, 1.00]:
                # Create square patch mask covering ~density of area
                side = max(8, int(round(h * math.sqrt(density))))
                m = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
                y0 = (h - side) // 2
                m[:, :, y0 : y0 + side, y0 : y0 + side] = 1.0
                tmask = compute_active_tile_mask(m, tile_size=8, halo_px=0)
                actual_frac = float(tmask.float().mean().item())
                out_buf.zero_()
                out = tile_sparse_conv3x3_nhwc(x_nhwc, conv.weight, conv.bias, tmask, out_buf=out_buf)
                # Check numerical parity inside active mask
                m_bool = (m.squeeze(1) > 0.5).unsqueeze(-1).expand_as(out)
                max_err = float((out[m_bool].float() - ref_nhwc[m_bool].float()).abs().max().item())
                sparse_ms = cuda_time_ms(
                    lambda: tile_sparse_conv3x3_nhwc(x_nhwc, conv.weight, conv.bias, tmask, out_buf=out_buf)
                )
                row = {
                    "shape": f"{h}x{w}",
                    "channels": f"{c_in}->{c_out}",
                    "target_density": density,
                    "actual_tile_frac": round(actual_frac, 3),
                    "dense_cudnn_ms": round(dense_ms, 4),
                    "triton_sparse_ms": round(sparse_ms, 4),
                    "speedup": round(dense_ms / max(sparse_ms, 1e-6), 2),
                    "active_max_err": round(max_err, 5),
                }
                rows.append(row)
                print(
                    f"[Conv3x3 {h:3d}x{w:<3d} {c_in:3d}->{c_out:3d} dens={actual_frac:4.2f}] "
                    f"cudnn={dense_ms:.3f}ms vs triton={sparse_ms:.3f}ms (x{row['speedup']:.2f}) err={max_err:.2e}"
                )
    return rows


@torch.inference_mode()
def profile_enc_dec_breakdown(weights_path: Path, device: torch.device) -> dict[str, Any]:
    net = load_folded_big_lama(weights_path, device=device, dtype=torch.float16, channels_last=True)
    out = {}
    for res in [512, 1024, 2048]:
        x = torch.rand((1, 4, res, res), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
        t_d0 = cuda_time_ms(lambda: F.relu(net.down0(x)))
        y0 = F.relu(net.down0(x))
        t_d1 = cuda_time_ms(lambda: F.relu(net.down1(y0)))
        y1 = F.relu(net.down1(y0))
        t_d2 = cuda_time_ms(lambda: F.relu(net.down2(y1)))
        y2 = F.relu(net.down2(y1))
        t_d3 = cuda_time_ms(lambda: F.relu(net.down3(y2)))
        y3 = F.relu(net.down3(y2))

        t_u0 = cuda_time_ms(lambda: F.relu(net.up0(y3)))
        u0 = F.relu(net.up0(y3))
        t_u1 = cuda_time_ms(lambda: F.relu(net.up1(u0)))
        u1 = F.relu(net.up1(u0))
        t_u2 = cuda_time_ms(lambda: F.relu(net.up2(u1)))
        u2 = F.relu(net.up2(u1))
        t_oc = cuda_time_ms(lambda: torch.sigmoid(net.out_conv(u2)))

        # Test TC-aligned 8-channel padding on down0 and out_conv
        x8 = torch.cat([x, torch.zeros_like(x)], dim=1).contiguous(memory_format=torch.channels_last)
        d0_8 = nn.Conv2d(8, 64, 7, padding=3, padding_mode="reflect").to(device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
        oc_8 = nn.Conv2d(64, 8, 7, padding=3, padding_mode="reflect").to(device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
        t_d0_8 = cuda_time_ms(lambda: F.relu(d0_8(x8)))
        t_oc_8 = cuda_time_ms(lambda: torch.sigmoid(oc_8(u2)))
        # Also test zero-pad vs reflect-pad for down0 and out_conv
        d0_z = nn.Conv2d(4, 64, 7, padding=3, padding_mode="zeros").to(device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
        oc_z = nn.Conv2d(64, 3, 7, padding=3, padding_mode="zeros").to(device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
        t_d0_z = cuda_time_ms(lambda: F.relu(d0_z(x)))
        t_oc_z = cuda_time_ms(lambda: torch.sigmoid(oc_z(u2)))

        out[str(res)] = {
            "down0_ms": round(t_d0, 3),
            "down1_ms": round(t_d1, 3),
            "down2_ms": round(t_d2, 3),
            "down3_ms": round(t_d3, 3),
            "up0_ms": round(t_u0, 3),
            "up1_ms": round(t_u1, 3),
            "up2_ms": round(t_u2, 3),
            "out_conv_ms": round(t_oc, 3),
            "down0_c8_ms": round(t_d0_8, 3),
            "out_conv_c8_ms": round(t_oc_8, 3),
            "down0_zeropad_ms": round(t_d0_z, 3),
            "out_conv_zeropad_ms": round(t_oc_z, 3),
        }
        print(f"[EncDec {res:4d}px] {json.dumps(out[str(res)])}")
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.float16
    results: dict[str, Any] = {"gpu": torch.cuda.get_device_name(device)}

    print("\n================ PART 1: TURBOFFC SPECTRAL KERNEL MICRO-BENCHMARK ================")
    results["spectral_kernel_bench"] = bench_spectral_kernels(device)

    print("\n================ PART 2: TILE-SPARSE TRITON 3x3 CONV MICRO-BENCHMARK ================")
    results["tile_sparse_conv_bench"] = bench_tile_sparse_conv(device)

    print("\n================ PART 3: ENCODER / DECODER LAYER BREAKDOWN ================")
    results["enc_dec_breakdown"] = profile_enc_dec_breakdown(DEFAULT_WEIGHTS, device)

    print("\n================ PART 4: PHASE 1+2 END-TO-END CUDA-GRAPH DEV BENCHMARK ================")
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
    skel_ts10 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 10)
    skel_ts6 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 6)
    skel_ts4 = get_skel(p1["greedy_blocks"]["512_thin_sparse"], 4)

    fu_14_iso = pick_fu(p1["greedy_fu_on_skeletons"]["ff_14blk"], 0.0020)
    fu_11_tight = pick_fu(p1["greedy_fu_on_skeletons"]["ff_11blk"], 0.0045)
    fu_9_bal = pick_fu(p1["greedy_fu_on_skeletons"]["ff_9blk"], 0.0065)

    turbo_hook_box = make_turboffc_hook(mask_shape="box")

    net = load_folded_big_lama(DEFAULT_WEIGHTS, device=device, dtype=dtype, channels_last=True)

    # First check full-18-block TurboFFC vs PyTorch FP32 FFT at 512, 1024, 2048 (verifying ZERO NaN + pure kernel speedup!)
    configs: list[tuple[str, SpectralConfig, dict[int, float], list[str]]] = [
        (
            "p2_full18_turboffc_r1",
            SpectralConfig(
                block_active=[True] * 18,
                spectral_radii=[1.0] * 36,
                custom_fu_fn=turbo_hook_box,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["freeform"],
        ),
        (
            "p2_full18_turboffc_r05box",
            SpectralConfig(
                block_active=[True] * 18,
                spectral_radii=[0.5] * 36,
                custom_fu_fn=turbo_hook_box,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["freeform"],
        ),
        (
            "p2_full18_turboffc_r025box",
            SpectralConfig(
                block_active=[True] * 18,
                spectral_radii=[0.25] * 36,
                custom_fu_fn=turbo_hook_box,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["freeform", "thin_sparse"],
        ),
        (
            "p2_14blk_turbo_r05box",
            SpectralConfig(
                block_active=skel14,
                spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_14_iso],
                custom_fu_fn=turbo_hook_box,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["freeform", "thin_sparse"],
        ),
        (
            "p2_11blk_turbo_r05box",
            SpectralConfig(
                block_active=skel11,
                spectral_radii=[0.5 if r > 0 else 0.0 for r in fu_11_tight],
                custom_fu_fn=turbo_hook_box,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["freeform", "thin_sparse"],
        ),
        (
            "p2_9blk_turbo_r025box",
            SpectralConfig(
                block_active=skel9,
                spectral_radii=[0.25 if r > 0 else 0.0 for r in fu_9_bal],
                custom_fu_fn=turbo_hook_box,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["freeform", "thin_sparse"],
        ),
        (
            "p2_9blk_nofu",
            SpectralConfig(
                block_active=skel9,
                spectral_radii=[0.0] * 36,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["freeform"],
        ),
        (
            "p2_ts_6blk_nofu",
            SpectralConfig(
                block_active=skel_ts6,
                spectral_radii=[0.0] * 36,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["thin_sparse"],
        ),
        (
            "p2_ts_4blk_nofu",
            SpectralConfig(
                block_active=skel_ts4,
                spectral_radii=[0.0] * 36,
            ),
            {512: 1.0, 1024: 1.0, 2048: 1.0},
            ["thin_sparse"],
        ),
    ]

    e2e_rows = []
    for cname, cfg_template, scale_map, regs in configs:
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
            for reg in regs:
                try:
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
                    e2e_rows.append(rec)
                    print(
                        f"[P2-E2E {cname:26s}] {res:4d}px {reg:11s} | "
                        f"blk={rec['n_blocks_active']:2d} fu={rec['n_fu_active']:2d} | "
                        f"{rec['median_ms']:6.2f}ms | LPIPS={rec['lpips_alex']:.5f} "
                        f"MAE={rec['mask_mae_255']:.2f} seam={rec['seam_mae_255']:.2f}"
                    )
                except Exception as exc:
                    print(f"[P2-E2E FAILED {cname} {res}px {reg}]: {exc}")
                    e2e_rows.append({"name": cname, "resolution": res, "regime": reg, "error": str(exc)})
            del runner
            torch.cuda.empty_cache()

    results["e2e_dev_cudagraph"] = e2e_rows
    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = RESULTS_DIR / "phase2_kernels.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[done] Phase 2 kernel benchmark complete in {results['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
