# TurboFFC: Training-Free Spectral-Spatial Sparsity, Fused Triton Kernels, and Multi-Scale Detail Transfer for High-Resolution Big-LaMa Inpainting

## Summary

Pretrained Big-LaMa (`FFCResNetGenerator`, 18 `FFCResnetBlock`s = 36 Fast Fourier Convolution layers, 51.2M parameters) achieves strong high-resolution inpainting quality but runs at 149.8 ms at `1024×1024` and 793.6 ms at `2048×2048` on an NVIDIA L4 GPU even after exact FP64 BatchNorm folding, FP16 `channels_last` execution, and CUDA Graph capture (`Folded FP16 + CUDA Graph`). We show that three orthogonal, strictly training-free mechanisms combine to accelerate pretrained Big-LaMa by **5.88×–13.25× over `Folded FP16 + CUDA Graph`** and **7.61×–17.32× over stock FP32 PyTorch** at `1024×1024` and `2048×2048` on held-out test images (`n=40`), while keeping AlexNet LPIPS degradation bounded within `ΔLPIPS ≤ +0.00871` on irregular `freeform` holes and `ΔLPIPS ≤ +0.00491` on `thin_sparse` strokes.

Our investigation also uncovered two concrete GPU systems findings on pretrained FFC models:

1. **Bimodal spectral-depth redundancy:** Across Big-LaMa's 36 `FourierUnit`s, 19 middle-depth spectral units (concentrated in blocks `B8`–`B14`) can be zeroed on `512×512` `freeform` inputs with `ΔLPIPS = +0.00032`, while `thin_sparse` strokes tolerate removing 12 of 18 residual blocks and all 36 `FourierUnit`s (`3.73×` speedup at `512×512`, `ΔLPIPS = +0.00250` on held-out test).
2. **CUDA 12.8 cuFFT non-Hermitian Nyquist leakage and reflection-padding copies:** Replacing PyTorch cuFFT and reflect-padded cuDNN convolutions with custom FP32-accumulated Triton Pruned-DFT and fused-reflect `3×3`/`7×7` kernels yields **1.51×–1.75× pure zero-pruning end-to-end speedup** over `Folded FP16 + CUDA Graph` on held-out test while simultaneously *improving* held-out LPIPS (`-0.00043` at `1024px`, `-0.00083` at `2048px`), Mask MAE, and seam error by eliminating a non-Hermitian `Im(DC)`-to-Nyquist leakage triggered when Big-LaMa's post-GEMM `ReLU` violates cuFFT's Hermitian C2R precondition on `128×128` and `256×256` grids.

---

## Experimental Setup & Evaluation Protocol

All experiments use 100% public assets frozen in `data/manifest.json` with SHA-256 checksums: official `big-lama.safetensors` weights (`AEmotionStudio/lama-inpainting`), high-resolution square crops from `DIV2K_valid_HR`, official `DF8K-Inpainting` irregular masks (`freeform`, mean coverage `9.25%`, max hole radius `15.0 / 29.8 / 59.3 px` at `512 / 1024 / 2048`), and deterministic scattered stroke masks (`thin_sparse`, mean coverage `2.56%`, max stroke radius `5.5 / 11.4 / 22.1 px`). The dataset is strictly partitioned into `dev` (`n=24` images, used exclusively for all probes, kernel tuning, greedy pruning, and multi-scale schedule search) and held-out `test` (`n=40` images, evaluated only after all candidate configurations were locked).

All reported metrics come from the unmodified `eval_harness.py` (SHA-256 verified identical to the original kit) on an NVIDIA L4 (24 GB VRAM, 48 MB L2 cache, PyTorch `2.11.0+cu128`, Triton `3.6.0`). Latency is the median across `40 images × 3 repeats` timed with CUDA Events after a 64 MB L2 cache flush before each forward pass. Quality is scored on exact composites (`img * (1 - mask) + pred * mask`) using AlexNet LPIPS (lower is better), PSNR (dB), SSIM, inside-mask MAE (`0–255` scale), blotch rate (`%` of masked pixels with error `>40/255`), and 8-pixel inner seam ring MAE (`seam_mae_255`). Every candidate strictly zeroes masked pixels (`img * (1 - mask)`) prior to any downsampling, matching, or blending, and exact BN-folding parity between `StockBigLama` and `FoldedBigLama` is verified via `NVIDIA_TF32_OVERRIDE=0 python eval_harness.py --verify-folding` (yielding matching stock and folded baseline LPIPS across all 6 test cells).

*Reproducibility note on unmodified `eval_harness.py`:* Line 407 of the immutable harness references `{split}` instead of `{args.split}` in a final `print()` statement executed *after* writing the verified JSON record and visual strips. To preserve `eval_harness.py` byte-for-byte unchanged, we invoke `python eval_harness.py` with one `(resolution, regime)` pair per call and confirm each appended record in `results/experiments.jsonl`.

---

## Held-Out Test Results (`n=40`, NVIDIA L4)

We evaluate two baselines (`Stock FP32 PyTorch` and `Folded FP16 + CUDA Graph`) against four locked TurboFFC profiles:
- **`TurboFFC Exact Kernels`** (`candidate_kernel_only.py`): All 18 blocks and 36 `FourierUnit`s active at full spectrum; replaces only cuFFT and reflect-padded convolutions with custom Triton kernels.
- **`TurboFFC Iso`** (`candidate_iso.py`): High-fidelity tier pairing spectral-depth pruning with native-resolution `256×256` active-tile batching on `thin_sparse` and higher-scale (`768` / `1024`) coarse-to-fine restoration on `freeform`.
- **`TurboFFC Balanced`** (`candidate.py`, primary): Mask-adaptive routing (`thick_core_frac < 0.008` computed in `<0.1 ms` via GPU morphological erosion) combining pruned Triton backbones, partial-convolution multi-scale inference (`512` at `1K`, `768` at `2K`), FP16 boundary-harmonic seam correction, and zero-unfold Triton Patch-HF detail transfer.
- **`TurboFFC UltraFast`** (`candidate_ultrafast.py`): Maximum-throughput tier using `512×512` coarse inference for both `1024px` and `2048px`.

| Res & Regime | Method | Median (ms) | vs Strong | vs Stock | LPIPS | ΔLPIPS | PSNR (dB) | MAE (/255) | Blotch (%) | Seam MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **512 Freeform** | Stock FP32 PyTorch | 50.55 | 0.58× | 1.00× | 0.01765 | +0.00000 | 32.40 | 15.24 | 9.85 | 15.13 |
| | Folded FP16 + CUDA Graph | 29.54 | 1.00× | 1.71× | 0.01765 | +0.00000 | 32.40 | 15.25 | 9.86 | 15.13 |
| | TurboFFC Exact Kernels | 19.25 | 1.53× | 2.63× | 0.01765 | +0.00000 | 32.40 | 15.25 | 9.85 | 15.13 |
| | TurboFFC Iso | 14.12 | 2.09× | 3.58× | 0.02193 | +0.00428 | 32.05 | 16.39 | 10.94 | 16.24 |
| | **TurboFFC Balanced** | **11.19** | **2.64×** | **4.52×** | **0.02391** | **+0.00626** | **32.05** | **16.57** | **11.00** | **16.40** |
| | TurboFFC UltraFast | 9.81 | 3.01× | 5.15× | 0.02599 | +0.00834 | 31.69 | 17.40 | 11.85 | 17.20 |
| **512 Thin Sparse** | Stock FP32 PyTorch | 51.09 | 0.58× | 1.00× | 0.00535 | +0.00000 | 38.83 | 12.84 | 6.50 | 12.84 |
| | Folded FP16 + CUDA Graph | 29.59 | 1.00× | 1.73× | 0.00535 | +0.00000 | 38.83 | 12.84 | 6.50 | 12.84 |
| | TurboFFC Exact Kernels | 19.16 | 1.54× | 2.67× | 0.00535 | +0.00000 | 38.83 | 12.84 | 6.50 | 12.84 |
| | **TurboFFC Balanced / Iso** | **7.93** | **3.73×** | **6.44×** | **0.00785** | **+0.00250** | **38.27** | **14.07** | **7.58** | **14.07** |
| **1024 Freeform** | Stock FP32 PyTorch | 193.86 | 0.77× | 1.00× | 0.02011 | +0.00000 | 32.20 | 15.55 | 10.20 | 14.22 |
| | Folded FP16 + CUDA Graph | 149.80 | 1.00× | 1.29× | 0.02011 | +0.00000 | 32.20 | 15.55 | 10.21 | 14.22 |
| | TurboFFC Exact Kernels | 98.81 | 1.52× | 1.96× | 0.01968 | **-0.00043** | 32.25 | 15.39 | 10.12 | 14.03 |
| | TurboFFC Iso | 54.23 | 2.76× | 3.57× | 0.02623 | +0.00612 | 31.78 | 16.30 | 10.99 | 14.91 |
| | **TurboFFC Balanced** | **25.49** | **5.88×** | **7.61×** | **0.02755** | **+0.00744** | **31.58** | **17.03** | **11.71** | **15.83** |
| | TurboFFC UltraFast | 17.40 | 8.61× | 11.14× | 0.03262 | +0.01251 | 31.35 | 18.19 | 12.77 | 16.66 |
| **1024 Thin Sparse** | Stock FP32 PyTorch | 195.65 | 0.77× | 1.00× | 0.00507 | +0.00000 | 39.07 | 12.58 | 6.94 | 12.57 |
| | Folded FP16 + CUDA Graph | 150.13 | 1.00× | 1.30× | 0.00507 | +0.00000 | 39.07 | 12.58 | 6.94 | 12.57 |
| | TurboFFC Exact Kernels | 99.26 | 1.51× | 1.97× | 0.00490 | **-0.00017** | 39.19 | 12.41 | 6.80 | 12.39 |
| | TurboFFC Iso (Active Tiles) | 47.99 | 3.13× | 4.08× | 0.00604 | **+0.00097** | 38.87 | 13.17 | 7.43 | 13.15 |
| | **TurboFFC Balanced** | **19.68** | **7.63×** | **9.94×** | **0.00844** | **+0.00337** | **37.66** | **15.32** | **9.69** | **15.31** |
| | TurboFFC UltraFast | 15.83 | 9.48× | 12.36× | 0.00951 | +0.00444 | 37.69 | 15.58 | 9.78 | 15.56 |
| **2048 Freeform** | Stock FP32 PyTorch | 1037.75 | 0.76× | 1.00× | 0.02266 | +0.00001 | 32.34 | 15.01 | 9.70 | 11.03 |
| | Folded FP16 + CUDA Graph | 793.61 | 1.00× | 1.31× | 0.02265 | +0.00000 | 32.34 | 15.01 | 9.69 | 11.03 |
| | TurboFFC Exact Kernels | 455.58 | 1.74× | 2.28× | 0.02182 | **-0.00083** | 32.52 | 14.73 | 9.46 | 10.83 |
| | TurboFFC Iso | 112.98 | 7.02× | 9.18× | 0.02897 | +0.00632 | 31.71 | 16.65 | 11.26 | 12.51 |
| | **TurboFFC Balanced** | **71.07** | **11.17×** | **14.60×** | **0.03136** | **+0.00871** | **31.99** | **16.26** | **11.02** | **13.14** |
| | TurboFFC UltraFast | 35.49 | 22.36× | 29.24× | 0.03719 | +0.01454 | 31.29 | 18.12 | 12.77 | 14.62 |
| **2048 Thin Sparse** | Stock FP32 PyTorch | 1037.51 | 0.76× | 1.00× | 0.00538 | +0.00000 | 39.63 | 11.36 | 5.69 | 10.75 |
| | Folded FP16 + CUDA Graph | 793.46 | 1.00× | 1.31× | 0.00538 | +0.00000 | 39.63 | 11.36 | 5.69 | 10.75 |
| | TurboFFC Exact Kernels | 454.43 | 1.75× | 2.28× | 0.00523 | **-0.00015** | 39.81 | 11.14 | 5.60 | 10.53 |
| | TurboFFC Iso (Active Tiles) | 103.19 | 7.69× | 10.05× | 0.00761 | **+0.00223** | 39.01 | 12.64 | 6.77 | 11.77 |
| | **TurboFFC Balanced** | **59.91** | **13.25×** | **17.32×** | **0.01029** | **+0.00491** | **37.95** | **14.77** | **9.07** | **14.18** |
| | TurboFFC UltraFast | 29.55 | 26.85× | 35.11× | 0.01290 | +0.00752 | 37.34 | 16.13 | 10.33 | 15.52 |

Table: Held-out test benchmark results (`n=40` images per resolution and mask regime on NVIDIA L4; ΔLPIPS measured relative to `Folded FP16 + CUDA Graph`).

![Held-Out Test Pareto Frontier](results/fig1_pareto_test.png)

Figure: Held-out test (`n=40`, NVIDIA L4) latency-vs-LPIPS Pareto frontiers across 512, 1024, and 2048 pixels for DF8K `freeform` and `thin_sparse` regimes. Horizontal dashed lines mark the `+0.010` (`freeform`) and `+0.005` (`thin_sparse`) perceptual budgets; `TurboFFC Balanced` satisfies both bounds across all resolutions at 2.6×–13.3× over `Folded FP16 + CUDA Graph` (4.5×–17.3× over Stock FP32).

![Held-Out 2048x2048 Visual Comparison](results/fig4_collage_2k.png)

Figure: Held-out `2048×2048` visual comparison on `test_025` showing full 2K canvases and 1:1 native `512×512` hole crops for both `freeform` and `thin_sparse` masks. `TurboFFC Balanced` (71.1 ms freeform, 59.9 ms thin_sparse) preserves fine painted lintel detail, architectural edges, and clean seams at 11.2×–13.2× over `Folded FP16 + CUDA Graph` (793.6 ms).

---

## Mechanistic Discovery: Why Pretrained FFCs Waste Compute at High Resolution

### 1. Hardware Bottleneck & L4 L2 Cache Spilling
Stage profiling of `FoldedBigLama` reveals super-linear latency scaling driven by L4's 48 MB L2 cache:
- At `512px` (`32.0 ms` stage sum), `FourierUnit` accounts for `40.7%` (`13.0 ms`), spatial `3×3` convs for `33.4%` (`10.7 ms`), and encoder+decoder for `17.1%` (`5.5 ms`).
- At `1024px` (`117.3 ms` sum), encoder+decoder jumps 9.9× to `54.2 ms` (`46.2%`) as `64 × 1024 × 1024` FP16 feature maps (134 MB) spill L2.
- At `2048px` (`668.5 ms` sum), `FourierUnit` jumps **10.7×** from `128×128` (`0.575 ms/layer`) to `256×256` (`6.172 ms/layer`, `226.6 ms` total = `33.9%`) because each unfused FP32 complex intermediate (`192 × 256 × 129 × 8 = 50.7 MB`) exceeds L2, forcing 7 full HBM round-trips per layer (`252` round-trips per image). Meanwhile, `down1`, `down2`, and `out_conv` spend `187.8 ms` largely inside PyTorch's separate `F.pad(..., mode="reflect")` HBM copies (`out_conv` alone drops from `77.4 ms` reflect-pad to `21.0 ms` zero-pad).

### 2. Bimodal Spectral-Depth Redundancy Across 36 FFC Layers
Per-layer Fourier energy telemetry and greedy backward elimination on `dev` expose a consistent structural pattern:
- **Low-frequency concentration:** Across all 36 `FourierUnit`s, `55%–94%` of spectral energy sits within normalized radius `r ≤ 0.50` (`40%–92%` within `r ≤ 0.25`). Box frequency cutoffs outperform radial cutoffs at identical radius (`r=0.50`: `ΔLPIPS = +0.00115` box vs `+0.00191` radial) and factor into separable 1D transforms.
- **Bimodal depth utilization:** Greedy FourierUnit elimination on full 18-block Big-LaMa (`512px freeform`) drops **19 of 36 `FourierUnit`s** (retaining only layers `[0, 1, 4, 5, 6, 8, 9, 12, 14, 15, 22, 23, 24, 30, 32, 33, 34]`) with `ΔLPIPS = +0.00032` on all 24 `dev` images. Essential spectral units cluster at early hole-bridging blocks (`B0`–`B7`) and deep global re-synthesis blocks (`B11`–`B17`), while middle blocks (`B8`–`B10`, `B13`–`B14`) are almost entirely redundant.
- **Strong mask-thickness dependence:** On `thin_sparse` strokes (`max_radius ≤ 11.4 px` at `1K`), local convolutions suffice across short gaps, allowing **12 of 18 residual blocks and all 36 `FourierUnit`s** (`skel_ts6 = [0, 1, 9, 11, 12, 15]`) to be skipped at `512px` with `ΔLPIPS = +0.00250` on held-out test. By contrast, aggressive block pruning at native `2048px freeform` (`max_radius = 59.3 px`) shrinks the effective receptive field below the hole diameter, which is why multi-scale execution at `512`/`768` preserves structural coherence while cutting quadratic pixel cost.

![Mechanistic Spectral-Depth Map](results/fig2_spectral_heatmap.png)

Figure: Single-layer `FourierUnit` drop sensitivity (left), single-block skip sensitivity (center), and global 2D Fourier radius cutoff trade-off (right) on `512×512` `freeform` dev images (`n=12`).

---

## Custom Triton Kernels & Numerical Discoveries

1. **FP16 cuFFT Overflow & CUDA 12.8 Non-Hermitian Nyquist Leakage:** Naive `fft_dtype="fp16"` (`ComplexHalf`) overflows to `NaN` on every power-of-2 latent grid at `1024px+` because positive ReLU activations sum past FP16 max (`65,504`) in unnormalized radix-2 butterflies. On CUDA 12.8 with `C=192` and `H, W ∈ {128, 256}`, PyTorch's GPU FP32 `torch.fft.irfftn` diverges sharply from exact CPU `irfftn` (`rel_L2 = 38.3%–38.7%`, `max_err = 6.0–6.4` at `r=1.00`, vs `0.06%–0.07%` for our Triton DFT) because Big-LaMa's post-GEMM `ReLU` produces non-zero `Im(DC)`—violating cuFFT's Hermitian C2R precondition—which cuFFT's fast 2D C2R kernel leaks into the `kx = W/2` Nyquist column (see `repro_cufft_nyquist_leak.py`); eliminating this leakage improves held-out LPIPS at `1024px` (`-0.00043`) and `2048px` (`-0.00083`).
2. **Fused Triton Pruned-DFT (`turboffc_kernels.py`):** We replace cuFFT with two FP32-accumulated Tensor-Core Triton kernels that match exact CPU `irfftn` with zero overflow:
   - *Single-pass SRAM 2D Pruned-DFT (`H, W ≤ 64`):* Loads each channel slice once into registers/SRAM, computes both 1D horizontal and vertical orthonormal DFTs via `tl.dot`, and writes directly to the packed `(K_act, 384)` GEMM layout (`0.173–0.189 ms/layer`, **2.14× faster than PyTorch at `r=1.00`** and **4.13×–4.50× faster at `r=0.50 / 0.25`**).
   - *Two-stage Separable Pruned-DFT + Fused 4-Block Combine/Pack (`128×128`, `256×256`):* Eliminates dead high-frequency modes and full-grid complex buffers, cutting `256×256` `FourierUnit` latency from `6.12 ms/layer` (`220 ms` for 36 layers) to **`0.444 ms/layer` (`16.0 ms`, 13.77× faster)** at `r=0.25`, **`0.910 ms/layer` (6.66×)** at `r=0.50`, and **`2.96 ms/layer` (2.11×)** even at full spectrum `r=1.00`.
3. **Fused-Reflect-Pad & Early-Exit Tile-Sparse Triton Convolutions (`turboffc_kernels.py`):** Computing reflection boundary indices in 2 register instructions inside an implicit-GEMM Triton kernel eliminates every `F.pad(..., mode="reflect")` HBM copy across all 72 FFC `3×3` convs, stride-2 `down1`/`down2`/`down3`, and `7×7` `out_conv`. Even at **100% density** (zero approximation), Triton beats cuDNN by **1.21×–1.33×** on `128→512` and **2.54×–2.71×** on `384→128` (`max_err = 1.95e-3`), and reaches **10.3×–18.3×** at `12–25%` active-tile density with static CUDA-Graph launch grids.
4. **Zero-Unfold Output-Stationary Triton Patch-HF Transfer (`multiscale_detail.py`):** Naive PyTorch `F.unfold`/`F.fold` patch matching at `2048px` allocates ~600 MB of overlapping patch buffers; computing active query/key grids via `max_pool2d`/`avg_pool2d` and synthesizing 4-tap bilinear overlap-add residuals directly in an early-exit `16×16` tile-sparse Triton kernel alongside FP16 boundary-harmonic seam blending adds under `5 ms` at `1024px` and `15 ms` at `2048px` while cutting multi-scale `ΔLPIPS` by `37%–38%`.

---

## Additive Component Ablation (`dev`, `n=24`)

The table below isolates the exact latency and perceptual contribution of each stage on `dev` (`n=24`) relative to `Folded FP16 + CUDA Graph`:

| Resolution | Additive Stage | Median (ms) | Speedup vs Strong | LPIPS | ΔLPIPS | MAE (/255) | Seam MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| **1024 Freeform** | 0. Folded FP16 + CUDA Graph (Baseline) | 146.68 | 1.00× | 0.02400 | +0.00000 | 15.70 | 13.74 |
| | 1. + Triton DFT & Fused-Reflect Enc/Dec/3×3 (18blk, 36FU) | 96.98 | 1.51× | 0.02359 | **-0.00041** | 15.47 | 13.52 |
| | 2. + Phase 1 Spectral Pruning (18blk, 17/36 FU) | 85.92 | 1.71× | 0.02519 | +0.00119 | 15.65 | 13.55 |
| | 3. + Phase 1 Block+FU Pruning (14blk, 12/36 FU) | 71.78 | 2.04× | 0.02901 | +0.00501 | 16.82 | 14.30 |
| | 4. + Phase 3 Coarse `S=512` (18blk, 17FU; no seam/HF) | 18.22 | 8.05× | 0.03867 | +0.01467 | 16.98 | 15.30 |
| | 5. + FP16 Boundary-Harmonic Seam Blend | 18.97 | 7.73× | 0.03846 | +0.01446 | 16.84 | 15.08 |
| | 6. + Zero-Unfold Triton Patch-HF Detail Transfer | 23.25 | 6.31× | 0.03305 | +0.00905 | 17.14 | 15.40 |
| | 6b. Locked Balanced (`S=512`, full 36FU, `τ=0.25`) | **25.82** | **5.68×** | **0.03180** | **+0.00780** | 17.11 | 15.48 |
| **2048 Freeform** | 0. Folded FP16 + CUDA Graph (Baseline) | 797.39 | 1.00× | 0.02727 | +0.00000 | 15.12 | 10.18 |
| | 1. + Triton DFT & Fused-Reflect Enc/Dec/3×3 (18blk, 36FU) | 454.56 | 1.75× | 0.02615 | **-0.00112** | 14.76 | 9.94 |
| | 2. + Phase 1 Spectral Pruning (18blk, 17/36 FU) | 393.71 | 2.03× | 0.02926 | +0.00199 | 15.28 | 9.95 |
| | 3. + Phase 3 Coarse `S=768` (18blk, 17FU; no seam/HF) | 51.20 | 15.57× | 0.03946 | +0.01219 | 15.98 | 12.14 |
| | 4. + FP16 Boundary-Harmonic Seam Blend | 56.16 | 14.20× | 0.03924 | +0.01197 | 15.90 | 11.93 |
| | 5. + Zero-Unfold Triton Patch-HF (`TurboFFC Balanced`) | **71.46** | **11.16×** | **0.03494** | **+0.00767** | **16.04** | **12.10** |

Table: Additive component ablation on `dev` (`n=24`, NVIDIA L4).

![Custom Triton Kernels and Additive Ablation](results/fig3_kernels_and_ablation.png)

Figure: (a) Custom Triton `FourierUnit` (2.1×–13.8×) and fused-reflect tile-sparse `3×3` convolution (2.6×–18.3×) micro-benchmark speedups on NVIDIA L4; (b) additive component ablation at `2048×2048` `freeform` (`dev`, `n=24`) showing how Phase 2 kernels cut baseline latency from 797 ms to 455 ms while improving LPIPS (`-0.0011`), coarse `S=768` drops latency to 51 ms at `+0.0122 ΔLPIPS`, and seam blending + zero-unfold Triton Patch-HF recover `-0.0045 ΔLPIPS` to finish at 71 ms (`+0.0077 ΔLPIPS`).

---

## Scope & Limitations

- **VRAM footprint:** Because `candidate.py` retains pre-captured CUDA Graphs for its coarse and native schedules alongside packed Triton weights, peak VRAM at `2048px` is `4.11 GB` for `TurboFFC Balanced` vs `4.00 GB` for `Folded FP16 + CUDA Graph` (`6.10 GB` for Stock FP32).
- **Fine periodic textures in large 2K holes:** Patch-HF detail transfer copies high-frequency texture residuals from unmasked regions of the same image; when a large `freeform` hole completely removes a unique non-repeating object, high-frequency restoration cannot hallucinate unseen semantic detail beyond the coarse `768px` Big-LaMa prior.
- **Hardware scope:** All latency measurements are specific to NVIDIA L4 (SM89, 300 GB/s HBM, 48 MB L2). On higher-bandwidth GPUs (A100/H100), absolute latencies drop further, while the relative contribution of L2 cache spilling shifts toward higher resolutions (`2048`–`4096px`).

---

## Reproducibility & Open-Source Artifacts

### Key Files
- `turboffc_kernels.py`: Open-source Triton kernels (Single-pass SRAM 2D Pruned-DFT, 2-stage Tensor-Core Separable Pruned-DFT + 4-block combine/pack, strided fused-reflect & early-exit tile-sparse `3×3` conv, fused-reflect stride-2 encoder convs, fused-reflect `7×7` `out_conv`).
- `multiscale_detail.py`: Anti-cheat partial-conv downsampling, FP16 multi-scale boundary-harmonic seam blending, zero-unfold output-stationary Triton Patch-HF transfer, active-tile batching, and mask-geometry thickness router.
- `candidate.py` (`turboffc_balanced`), `candidate_iso.py` (`turboffc_iso`), `candidate_ultrafast.py` (`turboffc_ultrafast`), `candidate_kernel_only.py` (`turboffc_kernel_exact`): Self-contained entry points for `eval_harness.py`.
- `sweeps/`: Self-contained unattended search scripts (`phase1_spectral_search.py`, `phase2_kernel_bench.py`, `phase3_multiscale_search.py`, `phase3b_unified_tuning.py`, `phase3c_dev_ablation_and_lock.py`).
- `make_publication_figures.py` & `results/`: `experiments.jsonl`, `fig1_pareto.png`, `fig1_pareto_test.png`, `fig2_spectral_heatmap.png`, `fig3_kernels_and_ablation.png`, `fig4_collage_2k.png`, and `visuals/`.

### Exact Reproduction Commands
```bash
cd turboffc
# 1. Verify exact FP32 BN folding parity (max_abs_diff = 3.368e-6)
NVIDIA_TF32_OVERRIDE=0 python eval_harness.py --verify-folding

# 2. Verify custom Triton kernel parity & micro-benchmark speedups
python sweeps/phase2_kernel_bench.py

# 3. Reproduce held-out test benchmarks (single res/regime per call due to immutable eval_harness.py:407 print bug)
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

# 4. Regenerate all figures and the 2K visual comparison collage
python plot_results.py
python make_publication_figures.py
```
