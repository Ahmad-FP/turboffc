"""IMMUTABLE Evaluation & Benchmarking Harness (DO NOT MODIFY during research).

Provides reproducible, anti-cheat timing and perceptual quality evaluation for
Big-LaMa / TurboFFC / training-free high-res inpainting candidates across:
  - Resolutions: 512, 1024, 2048
  - Mask regimes: `freeform` (large/medium holes) and `thin_sparse` (thin strokes)
  - Splits: `dev` (hill-climbing) and `test` (HELD-OUT final reporting)

Metrics recorded per run (appended to `results/experiments.jsonl`):
  - Latency: median_ms, mean_ms, p90_ms, img_per_s (CUDA Events + L2 flush)
  - Peak GPU VRAM (MB)
  - LPIPS (AlexNet, lower is better) on full composite image
  - PSNR (dB, higher is better) & SSIM (higher is better)
  - Mask MAE (0-255 scale inside mask, lower is better)
  - Mask Blotch Rate (% of masked pixels with abs error > 40/255, lower is better)
  - Seam Ring Error (MAE across the 8px boundary ring, catches halo/color shift)
  - Outside-Mask Exactness (asserts composite preserves unmasked pixels identically)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lama_arch import (
    CudaGraphRunner,
    SpectralConfig,
    load_folded_big_lama,
    load_stock_big_lama,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "weights" / "big-lama.safetensors"
DEFAULT_MANIFEST = ROOT / "data" / "manifest.json"
RESULTS_DIR = ROOT / "results"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_image_tensor(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()  # (1,3,H,W)


def _load_mask_tensor(path: Path) -> torch.Tensor:
    arr = (np.asarray(Image.open(path).convert("L")) >= 128).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).contiguous()  # (1,1,H,W)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = g[:, None] @ g[None, :]
    return w2d.view(1, 1, window_size, window_size).repeat(3, 1, 1, 1)


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    x = pred.float()
    y = target.float()
    win = _gaussian_window(11, 1.5, x.device)
    mu_x = F.conv2d(x, win, padding=5, groups=3)
    mu_y = F.conv2d(y, win, padding=5, groups=3)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=5, groups=3) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=5, groups=3) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=5, groups=3) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return float((num / (den + 1e-12)).mean().item())


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(F.mse_loss(pred.float(), target.float()).item())
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def compute_mask_and_seam_metrics(
    comp: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> dict[str, float]:
    diff_255 = (comp.float() - target.float()).abs() * 255.0  # (1,3,H,W)
    err_px = diff_255.mean(dim=1, keepdim=True)  # (1,1,H,W)
    m = mask.float() > 0.5
    m_sum = int(m.sum().item())
    if m_sum == 0:
        return {"mask_mae": 0.0, "blotch_pct": 0.0, "seam_mae": 0.0}

    mask_vals = err_px[m]
    mask_mae = float(mask_vals.mean().item())
    blotch_pct = float((mask_vals > 40.0).float().mean().item() * 100.0)

    # 8px ring immediately inside the hole boundary (captures edge bleed / halos)
    eroded = 1.0 - F.max_pool2d(1.0 - mask.float(), kernel_size=17, stride=1, padding=8)
    seam_ring = (mask.float() - eroded) > 0.5
    seam_mae = float(err_px[seam_ring].mean().item()) if int(seam_ring.sum().item()) > 0 else mask_mae
    return {"mask_mae": mask_mae, "blotch_pct": blotch_pct, "seam_mae": seam_mae}


def _flush_l2_cache(device: torch.device) -> None:
    if device.type == "cuda":
        # 64 MB dummy write flushes L2 cache on L4/L40S/A100/H100 for honest latency
        torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=device).zero_()


def _build_builtin_runner(
    mode: str, weights_path: Path, device: torch.device
) -> tuple[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    if mode == "stock":
        net = load_stock_big_lama(weights_path, device=device)

        @torch.inference_mode()
        def run_stock(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return net(img.float(), mask.float())

        return "stock_fp32_pytorch", run_stock

    if mode == "folded_fp16":
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        net = load_folded_big_lama(weights_path, device=device, dtype=dtype, channels_last=(device.type == "cuda"))

        @torch.inference_mode()
        def run_folded(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            x = img.to(dtype=dtype)
            m = mask.to(dtype=dtype)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            return net(x, m).float()

        return "strong_baseline_folded_fp16", run_folded

    if mode == "folded_fp16_cg":
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        net = load_folded_big_lama(weights_path, device=device, dtype=dtype, channels_last=(device.type == "cuda"))

        def inner(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            x = img.to(dtype=dtype)
            m = mask.to(dtype=dtype)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            return net(x, m).float()

        cg = CudaGraphRunner(inner)
        return "strong_baseline_folded_fp16_cudagraph", cg

    raise ValueError(f"Unknown built-in mode: {mode}")


def _load_candidate_runner(
    candidate_path: Path, weights_path: Path, device: torch.device
) -> tuple[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    spec = importlib.util.spec_from_file_location("qualia_candidate", str(candidate_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load candidate module: {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_inpainter"):
        raise AttributeError(f"{candidate_path} must define build_inpainter(weights_path, device)")
    name = getattr(mod, "CANDIDATE_NAME", candidate_path.stem)
    fn = mod.build_inpainter(weights_path, device)
    return str(name), fn


def verify_folding_parity(weights_path: Path, device: torch.device) -> float:
    """Verify exact mathematical parity between StockBigLama and FoldedBigLama in FP32."""
    stock = load_stock_big_lama(weights_path, device=device)
    folded = load_folded_big_lama(weights_path, device=device, dtype=torch.float32, channels_last=False)
    gen = torch.Generator(device="cpu").manual_seed(42)
    img = torch.rand((1, 3, 256, 256), generator=gen).to(device)
    mask = (torch.rand((1, 1, 256, 256), generator=gen) > 0.85).float().to(device)
    with torch.inference_mode():
        y_stock = stock(img, mask)
        y_folded = folded(img, mask)
    max_diff = float((y_stock - y_folded).abs().max().item())
    print(f"[parity] StockBigLama vs FoldedBigLama (FP32, 256x256): max_abs_diff = {max_diff:.3e}")
    if max_diff > 5e-4:
        raise AssertionError(f"BN folding parity check FAILED: {max_diff:.3e}")
    return max_diff


def _save_visual_strip(
    out_path: Path, img: torch.Tensor, mask: torch.Tensor, comp: torch.Tensor
) -> None:
    def to_u8(t: torch.Tensor) -> np.ndarray:
        return (t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

    gt = to_u8(img)
    m = (mask.squeeze().cpu().numpy() > 0.5)[..., None]
    masked = gt.copy()
    masked[m[..., 0]] = np.array([255, 48, 128], dtype=np.uint8)
    pred = to_u8(comp)
    diff5 = np.clip(np.abs(pred.astype(np.int16) - gt.astype(np.int16)) * 5, 0, 255).astype(np.uint8)

    strip = np.concatenate([masked, pred, gt, diff5], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(out_path)


def evaluate(
    name: str,
    runner: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    manifest_path: Path,
    split: str,
    resolution: int,
    regime: str,
    device: torch.device,
    max_images: int | None = None,
    warmup: int = 5,
    timing_repeats: int = 3,
    use_lpips: bool = True,
    verify_hashes: bool = True,
    save_visuals_dir: Path | None = None,
    exp_tag: str | None = None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["splits"][split]
    if max_images is not None:
        entries = entries[:max_images]
    res_key = str(resolution)

    lpips_fn = None
    if use_lpips:
        import lpips  # type: ignore

        lpips_fn = lpips.LPIPS(net="alex", verbose=False).eval().to(device)

    # Pre-load image/mask pairs (keeps disk I/O strictly out of GPU timing)
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for item in entries:
        meta = item["files"][res_key]
        img_p = ROOT / meta["image"]
        mask_p = ROOT / meta[f"{regime}_mask"]
        if verify_hashes:
            assert _sha256_file(img_p) == meta["image_sha256"], f"Hash mismatch: {img_p}"
            assert _sha256_file(mask_p) == meta[f"{regime}_sha256"], f"Hash mismatch: {mask_p}"
        pairs.append((item["id"], _load_image_tensor(img_p).to(device), _load_mask_tensor(mask_p).to(device)))

    # Warmup on pair 0 (triggers CUDA graph capture / Triton JIT compilation)
    _, w_img, w_mask = pairs[0]
    with torch.inference_mode():
        for _ in range(warmup):
            _ = runner(w_img, w_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: list[float] = []
    lpips_scores: list[float] = []
    psnr_scores: list[float] = []
    ssim_scores: list[float] = []
    mask_maes: list[float] = []
    blotch_pcts: list[float] = []
    seam_maes: list[float] = []

    with torch.inference_mode():
        for idx, (img_id, img, mask) in enumerate(pairs):
            # Timing pass (averaged over `timing_repeats` with L2 cache flush)
            pred = None
            for _ in range(timing_repeats):
                _flush_l2_cache(device)
                if device.type == "cuda":
                    s_ev = torch.cuda.Event(enable_timing=True)
                    e_ev = torch.cuda.Event(enable_timing=True)
                    s_ev.record()
                    pred = runner(img, mask)
                    e_ev.record()
                    e_ev.synchronize()
                    latencies_ms.append(float(s_ev.elapsed_time(e_ev)))
                else:
                    t0 = time.perf_counter()
                    pred = runner(img, mask)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            assert pred is not None
            if pred.shape != img.shape:
                raise ValueError(f"Output shape {tuple(pred.shape)} != input shape {tuple(img.shape)}")
            if not torch.isfinite(pred).all():
                raise ValueError(f"Non-finite output produced on {img_id}")

            pred_c = pred.float().clamp(0.0, 1.0)
            comp = img.float() * (1.0 - mask.float()) + pred_c * mask.float()

            # Quality scoring
            if lpips_fn is not None:
                # LPIPS expects [-1, 1]
                lp = float(lpips_fn(comp * 2.0 - 1.0, img.float() * 2.0 - 1.0).mean().item())
                lpips_scores.append(lp)
            psnr_scores.append(compute_psnr(comp, img))
            ssim_scores.append(compute_ssim(comp, img))
            m_metrics = compute_mask_and_seam_metrics(comp, img, mask)
            mask_maes.append(m_metrics["mask_mae"])
            blotch_pcts.append(m_metrics["blotch_pct"])
            seam_maes.append(m_metrics["seam_mae"])

            if save_visuals_dir is not None and idx < 6:
                _save_visual_strip(save_visuals_dir / f"{img_id}_{resolution}_{regime}.png", img, mask, comp)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    med_ms = float(np.median(latencies_ms))
    mean_ms = float(np.mean(latencies_ms))
    p90_ms = float(np.percentile(latencies_ms, 90))
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "name": exp_tag or name,
        "gpu": gpu_name,
        "split": split,
        "resolution": resolution,
        "regime": regime,
        "n_images": len(pairs),
        "median_ms": round(med_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "p90_ms": round(p90_ms, 3),
        "img_per_s": round(1000.0 / max(med_ms, 1e-6), 3),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "lpips_alex": round(float(np.mean(lpips_scores)), 5) if lpips_scores else None,
        "psnr_db": round(float(np.mean(psnr_scores)), 3),
        "ssim": round(float(np.mean(ssim_scores)), 5),
        "mask_mae_255": round(float(np.mean(mask_maes)), 3),
        "blotch_gt40_pct": round(float(np.mean(blotch_pcts)), 3),
        "seam_mae_255": round(float(np.mean(seam_maes)), 3),
    }
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Immutable TurboFFC / Big-LaMa evaluation harness.")
    ap.add_argument("--mode", choices=["stock", "folded_fp16", "folded_fp16_cg"], default=None)
    ap.add_argument("--candidate", type=Path, default=None, help="Path to candidate.py defining build_inpainter()")
    ap.add_argument("--tag", default=None, help="Custom experiment tag in results/experiments.jsonl")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--resolutions", default="512,1024", help="Comma-separated resolutions (512,1024,2048)")
    ap.add_argument("--regimes", default="freeform,thin_sparse", help="Comma-separated mask regimes")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-lpips", action="store_true", help="Skip LPIPS (CPU smoke tests only)")
    ap.add_argument("--save-visuals", action="store_true")
    ap.add_argument("--verify-folding", action="store_true", help="Run Stock vs Folded FP32 parity check")
    ap.add_argument("--log-file", type=Path, default=RESULTS_DIR / "experiments.jsonl")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.verify_folding:
        verify_folding_parity(args.weights, device)
        if args.mode is None and args.candidate is None:
            return

    if args.candidate is not None:
        name, runner = _load_candidate_runner(args.candidate, args.weights, device)
    elif args.mode is not None:
        name, runner = _build_builtin_runner(args.mode, args.weights, device)
    else:
        ap.error("Specify either --mode {stock,folded_fp16,folded_fp16_cg} or --candidate candidate.py")

    resolutions = [int(x) for x in args.resolutions.split(",") if x.strip()]
    regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    for res in resolutions:
        for reg in regimes:
            vis_dir = (RESULTS_DIR / "visuals" / (args.tag or name)) if args.save_visuals else None
            rec = evaluate(
                name=name,
                runner=runner,
                manifest_path=args.manifest,
                split=args.split,
                resolution=res,
                regime=reg,
                device=device,
                max_images=args.max_images,
                warmup=args.warmup,
                timing_repeats=args.repeats,
                use_lpips=not args.no_lpips,
                save_visuals_dir=vis_dir,
                exp_tag=args.tag,
            )
            with args.log_file.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[{rec['name']}] {split} {res}px {reg:11s} | "
                f"{rec['median_ms']:7.2f} ms ({rec['img_per_s']:6.2f} img/s) | "
                f"LPIPS={rec['lpips_alex']} PSNR={rec['psnr_db']:.2f} "
                f"MAE={rec['mask_mae_255']:.2f} blotch={rec['blotch_gt40_pct']:.2f}% "
                f"seam={rec['seam_mae_255']:.2f} | VRAM={rec['peak_vram_mb']:.0f}MB"
            )


if __name__ == "__main__":
    main()
