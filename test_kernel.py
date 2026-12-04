"""Micro-benchmark & numerical correctness harness for custom TurboFFC spectral kernels.

Tests any custom `fu_fn(x1_bchw, w_fu, b_fu, radius)` against the exact PyTorch
band-limited FourierUnit reference across Big-LaMa latent shapes:
  - 64x64   (512px input)
  - 128x128 (1024px input)
  - 256x256 (2048px input)
with C_mid = 192 (spectral GEMM 384 -> 384).
"""
from __future__ import annotations

import argparse
import time
from typing import Callable

import torch
import torch.nn.functional as F


@torch.inference_mode()
def ref_bandlimited_fourier_unit(
    x1: torch.Tensor,
    w_fu: torch.Tensor,
    b_fu: torch.Tensor,
    radius: float = 1.0,
) -> torch.Tensor:
    b, c, h, w = x1.shape
    wf = w // 2 + 1
    ffted = torch.fft.rfftn(x1.float(), dim=(-2, -1), norm="ortho")
    ri = torch.stack((ffted.real, ffted.imag), dim=2).view(b, 2 * c, h, wf)
    ri_flat = ri.permute(0, 2, 3, 1).contiguous()

    if radius < 1.0:
        fy = torch.fft.fftfreq(h, device=x1.device).abs() * 2.0
        fx = torch.fft.rfftfreq(w, device=x1.device).abs() * 2.0
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        fmask = (yy * yy + xx * xx) <= (radius * radius + 1e-12)
        active = ri_flat[:, fmask, :].to(w_fu.dtype)
        mixed_active = F.relu_(F.linear(active, w_fu, b_fu))
        mixed = torch.zeros((b, h, wf, 2 * c), dtype=mixed_active.dtype, device=x1.device)
        mixed[:, fmask, :] = mixed_active
    else:
        mixed = F.relu_(F.linear(ri_flat.to(w_fu.dtype), w_fu, b_fu))

    c_out = mixed.float().view(b, h, wf, c, 2).permute(0, 3, 1, 2, 4).contiguous()
    c_complex = torch.complex(c_out[..., 0], c_out[..., 1])
    return torch.fft.irfftn(c_complex, s=(h, w), dim=(-2, -1), norm="ortho").to(x1.dtype)


def benchmark_kernel(
    fn: Callable[..., torch.Tensor],
    name: str,
    shapes: list[tuple[int, int]] = [(64, 64), (128, 128), (256, 256)],
    radii: list[float] = [1.0, 0.5, 0.25],
    reps: int = 30,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    c_mid = 192
    gen = torch.Generator(device="cpu").manual_seed(0)
    w_fu = (torch.randn((2 * c_mid, 2 * c_mid), generator=gen) * 0.05).to(device=device, dtype=dtype)
    b_fu = (torch.randn((2 * c_mid,), generator=gen) * 0.01).to(device=device, dtype=dtype)

    for h, w in shapes:
        x1 = torch.randn((1, c_mid, h, w), generator=gen).to(device=device, dtype=dtype)
        for r in radii:
            ref = ref_bandlimited_fourier_unit(x1, w_fu, b_fu, radius=r)
            out = fn(x1, w_fu, b_fu, r)
            max_err = float((out.float() - ref.float()).abs().max().item())
            mean_err = float((out.float() - ref.float()).abs().mean().item())

            for _ in range(5):
                _ = fn(x1, w_fu, b_fu, r)
            if device.type == "cuda":
                torch.cuda.synchronize()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(reps):
                    _ = fn(x1, w_fu, b_fu, r)
                e.record()
                e.synchronize()
                ms = float(s.elapsed_time(e)) / reps
            else:
                t0 = time.perf_counter()
                for _ in range(reps):
                    _ = fn(x1, w_fu, b_fu, r)
                ms = (time.perf_counter() - t0) * 1000.0 / reps

            print(
                f"[{name}] {h:3d}x{w:<3d} r={r:4.2f} | {ms:6.3f} ms/layer "
                f"(36x = {36*ms:6.2f} ms) | max_err={max_err:.2e} mean_err={mean_err:.2e}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark reference vs custom FourierUnit kernels.")
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    shapes = [(64, 64), (128, 128), (256, 256)] if torch.cuda.is_available() else [(64, 64)]
    benchmark_kernel(ref_bandlimited_fourier_unit, "pytorch_ref", shapes=shapes, reps=args.reps)


if __name__ == "__main__":
    main()
