"""One-command public weights & dataset bootstrap for the TurboFFC research kit.

Downloads ONLY 100% public assets:
  1. `big-lama.safetensors` from HuggingFace (`AEmotionStudio/lama-inpainting`)
     (fallback: `fashn-ai/LaMa/big-lama.pt` or `Sanster/models` GitHub release)
  2. `DIV2K_valid_HR.zip` (100 public 2K photos from ETH Zurich CVL)
  3. Optional DF8K-Inpainting test masks from `CrisalixSA/rethined` via `gdown`
     + deterministic, seed-pinned public mask sets across 512 / 1024 / 2048:
       - `freeform`: medium/large irregular brush+box masks (10-25% coverage)
       - `thin_sparse`: thin scattered stroke masks (2-8% coverage)

Produces a SHA-256 frozen `data/manifest.json` split strictly into:
  - `dev`  (24 images): used for sweeps, ablations, and hill-climbing
  - `test` (40 images): HELD OUT for final Pareto charts & reporting
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
DATA_DIR = ROOT / "data"

BIG_LAMA_HF_REPO = "AEmotionStudio/lama-inpainting"
BIG_LAMA_HF_FILE = "big-lama.safetensors"
BIG_LAMA_DIRECT_URL = (
    "https://huggingface.co/AEmotionStudio/lama-inpainting/resolve/main/big-lama.safetensors"
)
DIV2K_VALID_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
DF8K_MASK_GDRIVE_ID = "1BzTVrzZ5Z4rKPPp0K5SO5fRe01Fs4dw5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[skip] {dest} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(tmp), url], check=True)
    except Exception:
        urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"[ok] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def ensure_weights() -> Path:
    dest = WEIGHTS_DIR / BIG_LAMA_HF_FILE
    if dest.exists() and dest.stat().st_size > 150_000_000:
        print(f"[skip] weights ready: {dest}")
        return dest
    try:
        from huggingface_hub import hf_hub_download

        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download(
            repo_id=BIG_LAMA_HF_REPO,
            filename=BIG_LAMA_HF_FILE,
            local_dir=str(WEIGHTS_DIR),
        )
        return Path(p)
    except Exception as exc:
        print(f"[warn] hf_hub_download failed ({exc}); falling back to direct curl")
        download_file(BIG_LAMA_DIRECT_URL, dest)
        return dest


def ensure_div2k() -> list[Path]:
    raw_dir = DATA_DIR / "raw_div2k"
    zip_path = DATA_DIR / "DIV2K_valid_HR.zip"
    if not raw_dir.exists() or len(list(raw_dir.rglob("*.png"))) < 64:
        download_file(DIV2K_VALID_URL, zip_path)
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
    imgs = sorted(raw_dir.rglob("*.png"))
    if len(imgs) < 64:
        raise RuntimeError(f"Expected >=64 DIV2K PNGs, found {len(imgs)} in {raw_dir}")
    return imgs


def try_download_df8k_masks() -> list[Path]:
    mask_dir = DATA_DIR / "raw_df8k_masks"
    if mask_dir.exists():
        found = sorted(p for p in mask_dir.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if len(found) >= 64:
            print(f"[skip] DF8K masks ready ({len(found)} files)")
            return found
    try:
        import gdown

        mask_dir.mkdir(parents=True, exist_ok=True)
        out_zip = DATA_DIR / "df8k_masks.zip"
        gdown.download(id=DF8K_MASK_GDRIVE_ID, output=str(out_zip), quiet=False)
        if out_zip.exists() and zipfile.is_zipfile(out_zip):
            with zipfile.ZipFile(out_zip, "r") as zf:
                zf.extractall(mask_dir)
        found = sorted(p for p in mask_dir.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        print(f"[ok] downloaded {len(found)} official DF8K masks")
        return found
    except Exception as exc:
        print(f"[info] DF8K Google Drive masks unavailable ({exc}); using deterministic LaMa-style freeform masks")
        return []


def center_crop_resize(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    side = min(w, h)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    cropped = im.crop((x0, y0, x0 + side, y0 + side))
    if side == size:
        return cropped.convert("RGB")
    return cropped.resize((size, size), Image.Resampling.LANCZOS).convert("RGB")


def generate_freeform_mask(size: int, seed: int) -> Image.Image:
    """Deterministic LaMa-style irregular thick-stroke + box mask (~12-22% area)."""
    rng = np.random.default_rng(seed)
    m = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(m)
    scale = size / 512.0

    # 3-5 irregular brush polylines
    for _ in range(int(rng.integers(3, 6))):
        n_verts = int(rng.integers(4, 10))
        x = float(rng.uniform(0.08 * size, 0.92 * size))
        y = float(rng.uniform(0.08 * size, 0.92 * size))
        angle = float(rng.uniform(0, 2 * math.pi))
        width = max(8, int(rng.uniform(22, 54) * scale))
        pts = [(x, y)]
        for _ in range(n_verts):
            angle += float(rng.uniform(-1.1, 1.1))
            step = float(rng.uniform(40, 140) * scale)
            x = float(np.clip(x + math.cos(angle) * step, 0, size - 1))
            y = float(np.clip(y + math.sin(angle) * step, 0, size - 1))
            pts.append((x, y))
        draw.line(pts, fill=255, width=width, joint="curve")
        r = width // 2
        for px, py in pts:
            draw.ellipse((px - r, py - r, px + r, py + r), fill=255)

    # 1-2 medium rectangular occlusions
    for _ in range(int(rng.integers(1, 3))):
        bw = int(rng.uniform(50, 140) * scale)
        bh = int(rng.uniform(40, 120) * scale)
        x0 = int(rng.integers(0, max(1, size - bw)))
        y0 = int(rng.integers(0, max(1, size - bh)))
        draw.rectangle((x0, y0, x0 + bw, y0 + bh), fill=255)

    return m


def generate_thin_sparse_mask(size: int, seed: int) -> Image.Image:
    """Deterministic thin scattered stroke mask (~3-7% area, models text/watermark strokes)."""
    rng = np.random.default_rng(seed)
    m = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(m)
    scale = size / 512.0

    # 4-8 localized clusters of thin strokes (like subtitles/callouts/watermarks)
    n_clusters = int(rng.integers(4, 9))
    for _ in range(n_clusters):
        cx = float(rng.uniform(0.1 * size, 0.9 * size))
        cy = float(rng.uniform(0.1 * size, 0.9 * size))
        cw = float(rng.uniform(55, 130) * scale)
        ch = float(rng.uniform(24, 70) * scale)
        n_lines = int(rng.integers(2, 4))
        stroke_w = max(3, int(rng.uniform(4, 9) * scale))
        for li in range(n_lines):
            ly = cy - ch * 0.5 + (li + 0.5) * (ch / n_lines)
            n_glyphs = int(rng.integers(4, 9))
            for gi in range(n_glyphs):
                gx = cx - cw * 0.5 + (gi + 0.5) * (cw / n_glyphs)
                gw = (cw / n_glyphs) * 0.65
                gh = (ch / n_lines) * 0.65
                # Draw 2-3 tiny crisp strokes inside each glyph cell
                for _ in range(int(rng.integers(2, 4))):
                    x0 = gx + rng.uniform(-gw * 0.5, gw * 0.5)
                    y0 = ly + rng.uniform(-gh * 0.5, gh * 0.5)
                    x1 = gx + rng.uniform(-gw * 0.5, gw * 0.5)
                    y1 = ly + rng.uniform(-gh * 0.5, gh * 0.5)
                    draw.line([(x0, y0), (x1, y1)], fill=255, width=stroke_w)
    return m


def build_manifest(
    src_imgs: list[Path],
    df8k_masks: list[Path],
    resolutions: tuple[int, ...] = (512, 1024, 2048),
    n_dev: int = 24,
    n_test: int = 40,
) -> Path:
    selected = src_imgs[: n_dev + n_test]
    splits = [("dev", selected[:n_dev]), ("test", selected[n_dev : n_dev + n_test])]

    manifest: dict[str, object] = {
        "source_dataset": "DIV2K_valid_HR",
        "df8k_masks_used": len(df8k_masks) >= (n_dev + n_test),
        "resolutions": list(resolutions),
        "regimes": ["freeform", "thin_sparse"],
        "splits": {},
    }

    global_idx = 0
    for split_name, files in splits:
        entries = []
        for f in files:
            im = Image.open(f).convert("RGB")
            item: dict[str, object] = {"id": f"{split_name}_{global_idx:03d}", "source": f.name, "files": {}}
            for res in resolutions:
                img_out = DATA_DIR / "prepared" / split_name / str(res) / "images" / f"{item['id']}.png"
                img_out.parent.mkdir(parents=True, exist_ok=True)
                if not img_out.exists():
                    center_crop_resize(im, res).save(img_out)

                # Freeform mask: prefer official DF8K mask if downloaded, else deterministic LaMa brush mask
                ff_out = DATA_DIR / "prepared" / split_name / str(res) / "freeform" / f"{item['id']}.png"
                ff_out.parent.mkdir(parents=True, exist_ok=True)
                if not ff_out.exists():
                    if len(df8k_masks) > global_idx:
                        raw_m = Image.open(df8k_masks[global_idx]).convert("L")
                        raw_m = raw_m.resize((res, res), Image.Resampling.NEAREST)
                        arr = (np.asarray(raw_m) >= 128).astype(np.uint8) * 255
                        Image.fromarray(arr, mode="L").save(ff_out)
                    else:
                        generate_freeform_mask(res, seed=10_000 + global_idx * 31 + res).save(ff_out)

                # Thin sparse stroke mask
                ts_out = DATA_DIR / "prepared" / split_name / str(res) / "thin_sparse" / f"{item['id']}.png"
                ts_out.parent.mkdir(parents=True, exist_ok=True)
                if not ts_out.exists():
                    generate_thin_sparse_mask(res, seed=50_000 + global_idx * 37 + res).save(ts_out)

                ff_cov = float((np.asarray(Image.open(ff_out)) >= 128).mean())
                ts_cov = float((np.asarray(Image.open(ts_out)) >= 128).mean())
                item["files"][str(res)] = {
                    "image": str(img_out.relative_to(ROOT)),
                    "image_sha256": sha256_file(img_out),
                    "freeform_mask": str(ff_out.relative_to(ROOT)),
                    "freeform_sha256": sha256_file(ff_out),
                    "freeform_cov": round(ff_cov, 4),
                    "thin_sparse_mask": str(ts_out.relative_to(ROOT)),
                    "thin_sparse_sha256": sha256_file(ts_out),
                    "thin_sparse_cov": round(ts_cov, 4),
                }
            entries.append(item)
            global_idx += 1
        manifest["splits"][split_name] = entries

    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[ok] wrote frozen manifest: {manifest_path} ({n_dev} dev, {n_test} test)")
    return manifest_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Bootstrap public Big-LaMa weights and benchmark data.")
    ap.add_argument("--skip-df8k", action="store_true", help="Skip Google Drive DF8K mask attempt")
    ap.add_argument("--resolutions", default="512,1024,2048", help="Comma-separated square resolutions")
    ap.add_argument("--n-dev", type=int, default=24)
    ap.add_argument("--n-test", type=int, default=40)
    args = ap.parse_args()

    res = tuple(int(x) for x in args.resolutions.split(",") if x.strip())
    w_path = ensure_weights()
    imgs = ensure_div2k()
    df8k = [] if args.skip_df8k else try_download_df8k_masks()
    build_manifest(imgs, df8k, resolutions=res, n_dev=args.n_dev, n_test=args.n_test)
    print(f"[done] weights={w_path} | ready to run `python eval_harness.py --mode stock`")


if __name__ == "__main__":
    main()
