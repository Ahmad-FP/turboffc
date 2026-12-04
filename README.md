# TurboFFC

**Training-Free Spectral-Spatial Sparsity, Fused Triton Kernels, and Multi-Scale Detail Transfer for High-Resolution Big-LaMa Inpainting**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pretrained **Big-LaMa** (`FFCResNetGenerator`, 18 `FFCResnetBlock`s = 36 Fast Fourier Convolution layers, 51.2M parameters) runs at `149.8 ms` at `1024×1024` and `793.6 ms` at `2048×2048` on an NVIDIA L4 even after exact FP64 BatchNorm folding, FP16 `channels_last`, and CUDA Graphs (`Folded FP16 + CUDA Graph`).

**TurboFFC** accelerates pretrained Big-LaMa with **zero retraining** by:
- **5.88×–13.25× over `Folded FP16 + CUDA Graph`** (**7.61×–17.32× over stock FP32 PyTorch**) at `1024×1024` and `2048×2048` on held-out test images (`n=40`, NVIDIA L4) within strict perceptual bounds (`ΔLPIPS ≤ +0.00871` on DF8K `freeform`, `≤ +0.00491` on `thin_sparse`).
- **1.51×–1.75× pure zero-pruning end-to-end speedup** (`TurboFFC Exact Kernels`, all 18 blocks & 36 FourierUnits active) while simultaneously **improving** held-out LPIPS (`-0.00043` at 1K, `-0.00083` at 2K), Mask MAE, blotch rate, and seam error by eliminating a non-Hermitian CUDA 12.8 cuFFT C2R Nyquist leakage.

Read the full technical report in **[REPORT.md](REPORT.md)**.

![Held-Out Test Pareto Frontier (n=40, NVIDIA L4)](results/fig1_pareto_test.png)

---

## Held-Out Test Summary (`n=40`, NVIDIA L4, Unmodified `eval_harness.py`)

| Resolution & Regime | Strong Baseline (`Folded FP16+CG`) | `TurboFFC Exact Kernels` (Zero Pruning) | `TurboFFC Iso` (High Fidelity) | **`TurboFFC Balanced` (Primary)** | `TurboFFC UltraFast` |
|---|---:|---:|---:|---:|---:|
| **512 Freeform** | 29.54 ms (LPIPS 0.01765) | 19.25 ms (**1.53×**, Δ +0.00000) | 14.12 ms (2.09×, Δ +0.00428) | **11.19 ms (2.64×, Δ +0.00626)** | 9.81 ms (3.01×, Δ +0.00834) |
| **512 Thin Sparse** | 29.59 ms (LPIPS 0.00535) | 19.16 ms (**1.54×**, Δ +0.00000) | 7.93 ms (3.73×, Δ +0.00250) | **7.93 ms (3.73×, Δ +0.00250)** | 7.93 ms (3.73×, Δ +0.00250) |
| **1024 Freeform** | 149.80 ms (LPIPS 0.02011) | 98.81 ms (**1.52×**, **Δ -0.00043**) | 54.23 ms (2.76×, Δ +0.00612) | **25.49 ms (5.88×, Δ +0.00744)** | 17.40 ms (8.61×, Δ +0.01251) |
| **1024 Thin Sparse** | 150.13 ms (LPIPS 0.00507) | 99.26 ms (**1.51×**, **Δ -0.00017**) | 47.99 ms (3.13×, **Δ +0.00097**) | **19.68 ms (7.63×, Δ +0.00337)** | 15.83 ms (9.48×, Δ +0.00444) |
| **2048 Freeform** | 793.61 ms (LPIPS 0.02265) | 455.58 ms (**1.74×**, **Δ -0.00083**) | 112.98 ms (7.02×, Δ +0.00632) | **71.07 ms (11.17×, Δ +0.00871)** | 35.49 ms (22.36×, Δ +0.01454) |
| **2048 Thin Sparse** | 793.46 ms (LPIPS 0.00538) | 454.43 ms (**1.75×**, **Δ -0.00015**) | 103.19 ms (7.69×, **Δ +0.00223**) | **59.91 ms (13.25×, Δ +0.00491)** | 29.55 ms (26.85×, Δ +0.00752) |

*(Speedups above are vs `Folded FP16 + CUDA Graph`. Against `Stock FP32 PyTorch` — 193.9 ms at 1K, 1,037.8 ms at 2K — `TurboFFC Balanced` reaches **7.61×–17.32×** and `UltraFast` reaches **11.14×–35.11×**.)*

![Held-Out 2048x2048 Visual Comparison](results/fig4_collage_2k.png)

---

## Key GPU Systems & Mechanistic Discoveries

1. **Big-LaMa × CUDA 12.8 cuFFT Non-Hermitian C2R Nyquist Leakage (`repro_cufft_nyquist_leak.py`):**
   Big-LaMa applies `ReLU` after its spectral `1×1` convolution, producing non-zero `Im(DC)` and violating cuFFT's Hermitian symmetry precondition for C2R transforms. On PyTorch `2.11.0+cu128` (`C=192`, `128×128` and `256×256` latent grids), GPU `torch.fft.irfftn` leaks `Im(DC)` into the `kx = W/2` Nyquist column (`rel_L2 = 38.3%–38.7%`, `max_err = 6.0–6.4` vs exact CPU `irfftn`). Replacing cuFFT with our FP32-accumulated Tensor-Core Triton Pruned-DFT cuts relative error to **`0.06%–0.07%`**, runs **2.1× faster at `r=1.00`** (**6.7×** at `r=0.50`, **13.8×** at `r=0.25`), and improves held-out 1K/2K LPIPS, MAE, and seam error.
2. **L4 48 MB L2 Cache Spilling & Fused-Reflect Tile-Sparse Triton Convolutions (`turboffc_kernels.py`):**
   At `2048px`, unfused FP32 complex buffers (`50.7 MB`) spill L4's 48 MB L2 (`10.7×` latency jump in `FourierUnit`), while separate `F.pad(..., mode="reflect")` HBM copies cost `187.8 ms`. Computing reflect-pad indices in registers inside implicit-GEMM Triton kernels beats cuDNN by **1.21×–2.71× at 100% density** and **10.3×–18.3× at 12–25% active-tile sparsity** with static CUDA-Graph launch grids.
3. **Bimodal Spectral-Depth Redundancy (`results/fig2_spectral_heatmap.png`):**
   Across 36 `FourierUnit`s, 19 middle-depth spectral layers (`B8`–`B14`) drop on `512px freeform` with `ΔLPIPS = +0.00032`, while `thin_sparse` strokes tolerate removing 12/18 residual blocks and all 36 `FourierUnit`s (`3.73×` at `512px`, `ΔLPIPS = +0.00250` held-out).

![Custom Triton Kernels and Additive Ablation](results/fig3_kernels_and_ablation.png)

---

## Quick Reproduction

All weights (`AEmotionStudio/lama-inpainting/big-lama.safetensors`), images (`DIV2K_valid_HR`), and masks (`DF8K-Inpainting` + deterministic `thin_sparse`) are 100% public and checksum-pinned in [`data/manifest.json`](data/manifest.json).

```bash
# 0. Install dependencies (PyTorch with CUDA + Triton + lpips + safetensors)
pip install -r requirements.txt

# 1. Reproduce the Big-LaMa x CUDA 12.8 cuFFT non-Hermitian C2R divergence (no downloads needed)
python repro_cufft_nyquist_leak.py

# 2. Download public Big-LaMa weights, DIV2K_valid_HR, and DF8K masks
python setup_data.py

# 3. Verify exact FP32 BatchNorm folding parity (max_abs_diff = 3.368e-6)
NVIDIA_TF32_OVERRIDE=0 python eval_harness.py --verify-folding

# 4. Run Triton kernel parity & micro-benchmarks
python sweeps/phase2_kernel_bench.py

# 5. Reproduce held-out test benchmarks (eval_harness.py SHA-256: d49860ea6e02b23fc1ed06d57685068a09dba879b51aa0651c654cd545c35a4c)
# Note: immutable eval_harness.py:407 prints {split} instead of {args.split} after writing
# results/experiments.jsonl; invoke one (res, regime) pair per call to keep the harness untouched.
for res in 512 1024 2048; do
  for reg in freeform thin_sparse; do
    python eval_harness.py --mode stock --split test --resolutions $res --regimes $reg || true
    python eval_harness.py --mode folded_fp16_cg --split test --resolutions $res --regimes $reg --save-visuals || true
    python eval_harness.py --candidate candidate_kernel_only.py --split test --resolutions $res --regimes $reg || true
    python eval_harness.py --candidate candidate_iso.py --split test --resolutions $res --regimes $reg --save-visuals || true
    python eval_harness.py --candidate candidate.py --split test --resolutions $res --regimes $reg --save-visuals || true
    python eval_harness.py --candidate candidate_ultrafast.py --split test --resolutions $res --regimes $reg --save-visuals || true
  done
done

# 6. Regenerate figures
python plot_results.py
python make_publication_figures.py
```

## Repository Map

- [`REPORT.md`](REPORT.md): Complete technical write-up, tables, mechanistic analysis, and additive ablations.
- [`turboffc_kernels.py`](turboffc_kernels.py): Custom Triton kernels (single-pass SRAM 2D Pruned-DFT, 2-stage separable Tensor-Core Pruned-DFT, fused-reflect & early-exit tile-sparse `3×3` conv, fused-reflect stride-2 encoder & `7×7` output convs).
- [`multiscale_detail.py`](multiscale_detail.py): Anti-cheat partial-conv downsampling, FP16 boundary-harmonic seam blending, zero-unfold output-stationary Triton Patch-HF detail transfer, active-tile batching, and morphological mask-thickness router.
- [`candidate.py`](candidate.py), [`candidate_iso.py`](candidate_iso.py), [`candidate_kernel_only.py`](candidate_kernel_only.py), [`candidate_ultrafast.py`](candidate_ultrafast.py): Locked operating points evaluated on the held-out `test` split.
- [`repro_cufft_nyquist_leak.py`](repro_cufft_nyquist_leak.py): 20-line standalone PyTorch reproducer for the CUDA 12.8 cuFFT non-Hermitian C2R Nyquist leak.
- [`eval_harness.py`](eval_harness.py), [`lama_arch.py`](lama_arch.py), [`setup_data.py`](setup_data.py): Clean-room Big-LaMa implementation and immutable evaluation harness.
- [`sweeps/`](sweeps/): End-to-end unattended search & micro-benchmark scripts.
- [`results/`](results/): Held-out & dev logs (`experiments.jsonl`, `phase*.json`) and publication figures (`fig1`–`fig4`).
