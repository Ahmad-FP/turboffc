"""Minimal standalone reproducer: Big-LaMa x CUDA 12.8 cuFFT non-Hermitian C2R Nyquist leakage.

Big-LaMa's FourierUnit runs:
    rfftn(x) -> concat(Re, Im) -> 1x1 Conv2d -> ReLU -> complex(Re, Im) -> irfftn

Because the post-GEMM ReLU acts independently on the real and imaginary channels,
it produces non-zero Im(DC) and Im(Nyquist), violating cuFFT's Hermitian symmetry
precondition for C2R transforms. On PyTorch + CUDA 12.8 (C=192, H=W in {128, 256}),
cuFFT's batched 2D C2R kernel leaks non-zero Im(DC) into the kx = W/2 Nyquist column
(~38% relative L2 error vs exact CPU irfftn), visibly degrading 1024px and 2048px
Big-LaMa inpainting quality.
"""
import torch

def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required to reproduce GPU vs CPU irfftn divergence"
    torch.manual_seed(0)
    C, H, W = 192, 256, 256

    # Non-negative activations (like post-ReLU FFC feature maps)
    x = torch.randn(1, C, H, W, device="cuda").clamp(min=0.0) * 6.0
    spec = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")

    # Simulate Big-LaMa's 1x1 spectral conv + ReLU -> non-zero Im(DC)
    w = torch.randn(2 * C, 2 * C, device="cuda") * 0.05
    ri = torch.cat([spec.real, spec.imag], dim=1)                 # (1, 2C, H, W//2+1)
    ri = torch.einsum("oc,bchw->bohw", w, ri).relu()              # ReLU breaks Im(DC) == 0
    z = torch.complex(ri[:, :C], ri[:, C:])

    y_gpu = torch.fft.irfftn(z, s=(H, W), dim=(-2, -1), norm="ortho")
    y_cpu = torch.fft.irfftn(z.cpu(), s=(H, W), dim=(-2, -1), norm="ortho").cuda()

    diff = (y_gpu - y_cpu).abs()
    rel_l2 = (diff.norm() / y_cpu.norm()).item()
    print(f"GPU vs CPU irfftn (C={C}, {H}x{W}): max_abs_diff = {diff.max().item():.4f} | rel_L2 = {rel_l2:.4%}")

    # Zeroing Im(DC) restores Hermitian symmetry and eliminates the divergence
    z_fixed = z.clone()
    z_fixed[..., 0, 0] = torch.complex(z_fixed[..., 0, 0].real, torch.zeros_like(z_fixed[..., 0, 0].imag))
    z_fixed[..., 0, W // 2] = torch.complex(z_fixed[..., 0, W // 2].real, torch.zeros_like(z_fixed[..., 0, W // 2].imag))
    z_fixed[..., H // 2, 0] = torch.complex(z_fixed[..., H // 2, 0].real, torch.zeros_like(z_fixed[..., H // 2, 0].imag))
    z_fixed[..., H // 2, W // 2] = torch.complex(z_fixed[..., H // 2, W // 2].real, torch.zeros_like(z_fixed[..., H // 2, W // 2].imag))
    y_gpu_fixed = torch.fft.irfftn(z_fixed, s=(H, W), dim=(-2, -1), norm="ortho")
    y_cpu_fixed = torch.fft.irfftn(z_fixed.cpu(), s=(H, W), dim=(-2, -1), norm="ortho").cuda()
    diff_fixed = (y_gpu_fixed - y_cpu_fixed).abs()
    print(f"After enforcing Hermitian real-only corners: max_abs_diff = {diff_fixed.max().item():.2e}")

if __name__ == "__main__":
    main()
