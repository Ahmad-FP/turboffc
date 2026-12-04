"""Clean-room PyTorch implementation of Big-LaMa (FFCResNetGenerator) with
exact FP64 BatchNorm folding, CUDA-graph capture, and research hooks for:
  - Per-layer 2D Fourier mode pruning / radial cutoff & spectral downsampling
  - Per-block residual skipping (18 FFCResnetBlocks = 36 FFC layers)
  - Drop-in custom Triton/CUDA fused spectral kernels (TurboFFC)
  - Drop-in active-mask block-sparse spatial convolution hooks
  - Per-layer spectral energy & norm telemetry

Loads official public `big-lama.safetensors` weights with strict key check
(all 989 tensors verified against the canonical `advimman/lama` layout).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


# ---------------------------------------------------------------------------
# 1. Exact canonical PyTorch Big-LaMa (unfolded FP32 reference)
# ---------------------------------------------------------------------------


class FourierUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 1) -> None:
        super().__init__()
        self.groups = groups
        self.conv_layer = nn.Conv2d(
            in_channels * 2,
            out_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_f32 = x.float()
        ffted = torch.fft.rfftn(x_f32, dim=(-2, -1), norm="ortho")
        # Interleaved real/imag channel ordering matching canonical advimman/lama:
        # (B, C, H, Wf) complex -> (B, C, 2, H, Wf) -> (B, 2*C, H, Wf)
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous().view(b, 2 * c, h, w // 2 + 1)
        ffted = self.relu(self.bn(self.conv_layer(ffted.to(self.conv_layer.weight.dtype))))
        ffted = ffted.float().view(b, c, 2, h, w // 2 + 1).permute(0, 1, 3, 4, 2).contiguous()
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        out = torch.fft.irfftn(ffted, s=(h, w), dim=(-2, -1), norm="ortho")
        return out.to(x.dtype)


class SpectralTransform(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.downsample = nn.AvgPool2d(kernel_size=(2, 2), stride=2) if stride == 2 else nn.Identity()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(out_channels // 2, out_channels // 2, groups=groups)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, groups=groups, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        padding_type: str = "reflect",
    ) -> None:
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout

        self.convl2l = (
            nn.Identity()
            if in_cl == 0 or out_cl == 0
            else nn.Conv2d(in_cl, out_cl, kernel_size, stride, padding, bias=False, padding_mode=padding_type)
        )
        self.convl2g = (
            nn.Identity()
            if in_cl == 0 or out_cg == 0
            else nn.Conv2d(in_cl, out_cg, kernel_size, stride, padding, bias=False, padding_mode=padding_type)
        )
        self.convg2l = (
            nn.Identity()
            if in_cg == 0 or out_cl == 0
            else nn.Conv2d(in_cg, out_cl, kernel_size, stride, padding, bias=False, padding_mode=padding_type)
        )
        self.convg2g = (
            nn.Identity()
            if in_cg == 0 or out_cg == 0
            else SpectralTransform(in_cg, out_cg, stride=stride)
        )

    def forward(self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_xl: Any = 0
        out_xg: Any = 0
        if self.ratio_gout != 1:
            out_xl = self.convl2l(x_l) + (self.convg2l(x_g) if not isinstance(self.convg2l, nn.Identity) else 0)
        if self.ratio_gout != 0:
            out_xg = self.convl2g(x_l) + (self.convg2g(x_g) if not isinstance(self.convg2g, nn.Identity) else 0)
        return out_xl, out_xg


class FFC_BN_ACT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        padding_type: str = "reflect",
    ) -> None:
        super().__init__()
        self.ffc = FFC(
            in_channels,
            out_channels,
            kernel_size,
            ratio_gin=ratio_gin,
            ratio_gout=ratio_gout,
            stride=stride,
            padding=padding,
            padding_type=padding_type,
        )
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.bn_l = nn.Identity() if ratio_gout == 1 else nn.BatchNorm2d(out_cl)
        self.bn_g = nn.Identity() if ratio_gout == 0 else nn.BatchNorm2d(out_cg)
        self.act_l = nn.Identity() if ratio_gout == 1 else nn.ReLU(inplace=True)
        self.act_g = nn.Identity() if ratio_gout == 0 else nn.ReLU(inplace=True)

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        x_l = self.act_l(self.bn_l(x_l)) if not isinstance(x_l, int) else x_l
        x_g = self.act_g(self.bn_g(x_g)) if not isinstance(x_g, int) else x_g
        return x_l, x_g


class FFCResnetBlock(nn.Module):
    def __init__(self, dim: int, padding_type: str = "reflect") -> None:
        super().__init__()
        self.conv1 = FFC_BN_ACT(dim, dim, 3, ratio_gin=0.75, ratio_gout=0.75, padding=1, padding_type=padding_type)
        self.conv2 = FFC_BN_ACT(dim, dim, 3, ratio_gin=0.75, ratio_gout=0.75, padding=1, padding_type=padding_type)

    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x_l, x_g = x
        id_l, id_g = x_l, x_g
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))
        return x_l + id_l, x_g + id_g


class ConcatTupleLayer(nn.Module):
    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x_l, x_g = x
        return torch.cat((x_l, x_g), dim=1)


class StockBigLama(nn.Module):
    """Canonical Big-LaMa generator (18 FFCResnetBlocks, 51.2M params)."""

    def __init__(self, n_blocks: int = 18) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),                                              # 0
            FFC_BN_ACT(4, 64, 7, ratio_gin=0.0, ratio_gout=0.0, padding=0),     # 1
            FFC_BN_ACT(64, 128, 3, ratio_gin=0.0, ratio_gout=0.0, stride=2, padding=1),   # 2
            FFC_BN_ACT(128, 256, 3, ratio_gin=0.0, ratio_gout=0.0, stride=2, padding=1),  # 3
            FFC_BN_ACT(256, 512, 3, ratio_gin=0.0, ratio_gout=0.75, stride=2, padding=1), # 4
        ]
        for _ in range(n_blocks):
            layers.append(FFCResnetBlock(512, padding_type="reflect"))          # 5..22
        layers += [
            ConcatTupleLayer(),                                                 # 23
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),  # 24
            nn.BatchNorm2d(256),                                                # 25
            nn.ReLU(inplace=True),                                              # 26
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),  # 27
            nn.BatchNorm2d(128),                                                # 28
            nn.ReLU(inplace=True),                                              # 29
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),   # 30
            nn.BatchNorm2d(64),                                                 # 31
            nn.ReLU(inplace=True),                                              # 32
            nn.ReflectionPad2d(3),                                              # 33
            nn.Conv2d(64, 3, kernel_size=7, padding=0),                         # 34
            nn.Sigmoid(),                                                       # 35
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """img: (B,3,H,W) in [0,1]; mask: (B,1,H,W) binary {0,1} where 1=hole."""
        masked_img = img * (1.0 - mask)
        x = torch.cat([masked_img, mask], dim=1)
        return self.model(x)


def load_raw_state_dict(weights_path: str | Path) -> dict[str, torch.Tensor]:
    """Load public big-lama safetensors or ckpt and normalize keys to `model.<idx>.*`."""
    p = Path(weights_path)
    if p.suffix == ".safetensors":
        raw = load_file(str(p), device="cpu")
    else:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        raw = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.startswith("model.generator.model."):
            out["model." + k[len("model.generator.model.") :]] = v
        elif k.startswith("generator.model."):
            out["model." + k[len("generator.model.") :]] = v
        elif k.startswith("model."):
            out[k] = v
    if not out:
        raise ValueError(f"Could not find generator keys in {weights_path}; sample keys: {list(raw.keys())[:5]}")
    return out


def load_stock_big_lama(weights_path: str | Path, device: str | torch.device = "cpu") -> StockBigLama:
    sd = load_raw_state_dict(weights_path)
    net = StockBigLama(n_blocks=18)
    missing, unexpected = net.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    return net.eval().to(device)


# ---------------------------------------------------------------------------
# 2. BN-Folded, Research-Hooked Big-LaMa (Strong Baseline + Sandbox)
# ---------------------------------------------------------------------------


def _bn_scale_shift(sd: dict[str, torch.Tensor], prefix: str, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    gamma = sd[f"{prefix}.weight"].double()
    beta = sd[f"{prefix}.bias"].double()
    mean = sd[f"{prefix}.running_mean"].double()
    var = sd[f"{prefix}.running_var"].double()
    scale = gamma / torch.sqrt(var + eps)
    shift = beta - mean * scale
    return scale, shift


def _fold_conv_bn(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: torch.Tensor,
    shift: torch.Tensor,
    transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.double()
    b = torch.zeros_like(scale) if bias is None else bias.double()
    if transposed:
        # ConvTranspose2d weight shape: (C_in, C_out, kH, kW)
        wf = w * scale.view(1, -1, 1, 1)
    else:
        wf = w * scale.view(-1, 1, 1, 1)
    bf = b * scale + shift
    return wf.float(), bf.float()


@dataclass
class SpectralConfig:
    """Knobs for spectral-spatial FFC research (36 FFC layers across 18 blocks)."""

    # Normalized frequency cutoff radius in [0.0, 1.0] per FFC layer (len 36).
    # 1.0 = full spectrum; 0.0 = skip FourierUnit completely (keep residual x1);
    # (0, 1) = keep only modes with (ky_norm^2 + kx_norm^2)^0.5 <= r (or box if mask_shape='box').
    spectral_radii: list[float] = field(default_factory=lambda: [1.0] * 36)
    mask_shape: str = "radial"  # "radial" | "box"

    # Optional spatial scale factor applied BEFORE rfftn and inverted AFTER irfftn (len 36).
    # e.g. 0.5 runs FourierUnit at H/2 x W/2 (4x fewer FFT & spectral GEMM elements!).
    spectral_scales: list[float] = field(default_factory=lambda: [1.0] * 36)

    # Which of the 18 FFCResnetBlocks execute (False = identity skip).
    block_active: list[bool] = field(default_factory=lambda: [True] * 18)

    # FFT compute precision: "fp32" (exact) or "fp16" (fast on power-of-2 shapes).
    fft_dtype: str = "fp32"

    # Optional custom fused spectral hook:
    # fn(x1_bchw, w_fu_2c_2c, b_fu_2c, layer_idx, cfg) -> out_bchw
    custom_fu_fn: Callable[..., torch.Tensor] | None = None

    # Optional custom spatial 3x3 conv hook (e.g., active-mask block-sparse Triton conv):
    # fn(x, weight, bias, mask_latent, layer_idx, branch_name) -> out
    spatial_conv_fn: Callable[..., torch.Tensor] | None = None

    # When True, records per-layer spectral/local energy statistics (disable during timing!).
    record_telemetry: bool = False


class _FoldedFFCLayer(nn.Module):
    """BN-folded FFC_BN_ACT (ratio_gin=0.75, ratio_gout=0.75, cl=128, cg=384)."""

    def __init__(self, sd: dict[str, torch.Tensor], prefix: str, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cl = 128
        self.cg = 384
        self.c_mid = 192

        sl, bl = _bn_scale_shift(sd, f"{prefix}.bn_l")
        sg, bg = _bn_scale_shift(sd, f"{prefix}.bn_g")

        # Fold bn_l into convl2l (bias=bl) and convg2l (bias=0, added once via convl2l)
        w_l2l, b_l2l = _fold_conv_bn(sd[f"{prefix}.ffc.convl2l.weight"], None, sl, bl)
        w_g2l, _ = _fold_conv_bn(sd[f"{prefix}.ffc.convg2l.weight"], None, sl, torch.zeros_like(bl))
        # Fold bn_g into convl2g (bias=bg) and convg2g.conv2 (bias=0)
        w_l2g, b_l2g = _fold_conv_bn(sd[f"{prefix}.ffc.convl2g.weight"], None, sg, bg)

        # Fuse convl2l (128->128) + convl2g (128->384) into one 128->512 3x3 conv
        self.conv_l_both = nn.Conv2d(128, 512, 3, padding=1, bias=True, padding_mode="reflect")
        self.convg2l = nn.Conv2d(384, 128, 3, padding=1, bias=False, padding_mode="reflect")
        with torch.no_grad():
            self.conv_l_both.weight.copy_(torch.cat([w_l2l, w_l2g], dim=0))
            self.conv_l_both.bias.copy_(torch.cat([b_l2l, b_l2g], dim=0))
            self.convg2l.weight.copy_(w_g2l)

        # SpectralTransform: conv1 (384->192) + BN, fu.conv_layer (384->384) + BN, conv2 (192->384) + sg
        s1, b1 = _bn_scale_shift(sd, f"{prefix}.ffc.convg2g.conv1.1")
        w_st1, b_st1 = _fold_conv_bn(sd[f"{prefix}.ffc.convg2g.conv1.0.weight"], None, s1, b1)
        sfu, bfu = _bn_scale_shift(sd, f"{prefix}.ffc.convg2g.fu.bn")
        w_fu, b_fu = _fold_conv_bn(sd[f"{prefix}.ffc.convg2g.fu.conv_layer.weight"], None, sfu, bfu)
        w_st2, _ = _fold_conv_bn(sd[f"{prefix}.ffc.convg2g.conv2.weight"], None, sg, torch.zeros_like(bg))

        # Store 1x1 convs as 2D matrices (C_out, C_in) for direct cuBLAS / Triton access
        self.register_buffer("w_st1", w_st1.squeeze(-1).squeeze(-1).contiguous())
        self.register_buffer("b_st1", b_st1.contiguous())
        self.register_buffer("w_fu", w_fu.squeeze(-1).squeeze(-1).contiguous())
        self.register_buffer("b_fu", b_fu.contiguous())
        self.register_buffer("w_st2", w_st2.squeeze(-1).squeeze(-1).contiguous())
        self._freq_mask_cache: dict[tuple[int, int, float, str, torch.device], torch.Tensor] = {}

    def _get_freq_mask(self, h: int, wf: int, radius: float, shape: str, device: torch.device) -> torch.Tensor:
        key = (h, wf, round(radius, 6), shape, device)
        m = self._freq_mask_cache.get(key)
        if m is None:
            fy = torch.fft.fftfreq(h, device=device).abs() * 2.0  # in [0, 1]
            fx = torch.fft.rfftfreq((wf - 1) * 2, device=device).abs() * 2.0  # in [0, 1]
            yy, xx = torch.meshgrid(fy, fx, indexing="ij")
            if shape == "box":
                m = (yy <= radius) & (xx <= radius)
            else:
                m = (yy * yy + xx * xx) <= (radius * radius + 1e-12)
            self._freq_mask_cache[key] = m
        return m

    def _run_fourier_unit(
        self,
        x1: torch.Tensor,
        cfg: SpectralConfig,
        telemetry: dict[str, Any] | None,
    ) -> torch.Tensor:
        radius = cfg.spectral_radii[self.layer_idx]
        if radius <= 0.0:
            return torch.zeros_like(x1)

        if cfg.custom_fu_fn is not None:
            return cfg.custom_fu_fn(x1, self.w_fu, self.b_fu, self.layer_idx, cfg)

        b, c, h, w = x1.shape
        scale = cfg.spectral_scales[self.layer_idx]
        orig_hw = (h, w)
        if scale < 1.0:
            sh = max(8, int(round(h * scale)) // 2 * 2)
            sw = max(8, int(round(w * scale)) // 2 * 2)
            x_in = F.interpolate(x1, size=(sh, sw), mode="bilinear", align_corners=False)
        else:
            x_in = x1

        bh, bw = x_in.shape[-2], x_in.shape[-1]
        wf = bw // 2 + 1
        fft_in = x_in.half() if (cfg.fft_dtype == "fp16" and (bh & (bh - 1) == 0) and (bw & (bw - 1) == 0)) else x_in.float()
        ffted = torch.fft.rfftn(fft_in, dim=(-2, -1), norm="ortho")  # (B, C, bh, wf) complex

        if telemetry is not None:
            power = (ffted.real.float().square() + ffted.imag.float().square()).mean(dim=(0, 1))
            telemetry.setdefault("fft_power_maps", {})[self.layer_idx] = power.detach().cpu()

        # Interleave (B, C, 2, bh, wf) -> (B, bh, wf, 2*C) for GEMM
        ri = torch.stack((ffted.real, ffted.imag), dim=2)  # (B, C, 2, bh, wf)
        ri_flat = ri.view(b, 2 * c, bh, wf).permute(0, 2, 3, 1).contiguous()  # (B, bh, wf, 2C)

        if radius < 1.0:
            fmask = self._get_freq_mask(bh, wf, radius, cfg.mask_shape, x1.device)
            # Only run the 384x384 GEMM on active frequency bins!
            active = ri_flat[:, fmask, :].to(self.w_fu.dtype)  # (B, K, 2C)
            mixed_active = F.relu_(F.linear(active, self.w_fu, self.b_fu))
            mixed = torch.zeros((b, bh, wf, 2 * c), dtype=mixed_active.dtype, device=x1.device)
            mixed[:, fmask, :] = mixed_active
        else:
            mixed = F.relu_(F.linear(ri_flat.to(self.w_fu.dtype), self.w_fu, self.b_fu))

        # Back to complex (B, C, bh, wf)
        c_out = mixed.to(fft_in.dtype).view(b, bh, wf, c, 2).permute(0, 3, 1, 2, 4).contiguous()
        c_complex = torch.complex(c_out[..., 0], c_out[..., 1])
        irfft = torch.fft.irfftn(c_complex, s=(bh, bw), dim=(-2, -1), norm="ortho").to(x1.dtype)

        if scale < 1.0:
            irfft = F.interpolate(irfft, size=orig_hw, mode="bilinear", align_corners=False)

        if telemetry is not None:
            telemetry.setdefault("fu_rel_norm", {})[self.layer_idx] = float(
                (irfft.float().norm() / (x1.float().norm() + 1e-8)).item()
            )
        return irfft

    def forward(
        self,
        x_l: torch.Tensor,
        x_g: torch.Tensor,
        cfg: SpectralConfig,
        mask_latent: torch.Tensor | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cfg.spatial_conv_fn is not None:
            l_both = cfg.spatial_conv_fn(
                x_l, self.conv_l_both.weight, self.conv_l_both.bias, mask_latent, self.layer_idx, "l_both"
            )
            g2l = cfg.spatial_conv_fn(
                x_g, self.convg2l.weight, None, mask_latent, self.layer_idx, "g2l"
            )
        else:
            l_both = self.conv_l_both(x_l)
            g2l = self.convg2l(x_g)

        # SpectralTransform: 1x1 conv1 -> ReLU -> FourierUnit -> + x1 -> 1x1 conv2
        b, _, h, w = x_g.shape
        xg_nhwc = x_g.permute(0, 2, 3, 1)  # (B, H, W, 384)
        x1_nhwc = F.relu_(F.linear(xg_nhwc, self.w_st1, self.b_st1))
        x1 = x1_nhwc.permute(0, 3, 1, 2).contiguous()  # (B, 192, H, W)

        fu_out = self._run_fourier_unit(x1, cfg, telemetry)
        st_sum = (x1 + fu_out).permute(0, 2, 3, 1)  # (B, H, W, 192)
        g2g = F.linear(st_sum, self.w_st2).permute(0, 3, 1, 2)  # (B, 384, H, W)

        out_l = F.relu_(l_both[:, : self.cl] + g2l)
        out_g = F.relu_(l_both[:, self.cl :] + g2g)
        return out_l, out_g


class _FoldedFFCResBlock(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor], block_idx: int) -> None:
        super().__init__()
        self.block_idx = block_idx
        p = f"model.{5 + block_idx}"
        self.conv1 = _FoldedFFCLayer(sd, f"{p}.conv1", layer_idx=2 * block_idx)
        self.conv2 = _FoldedFFCLayer(sd, f"{p}.conv2", layer_idx=2 * block_idx + 1)

    def forward(
        self,
        x_l: torch.Tensor,
        x_g: torch.Tensor,
        cfg: SpectralConfig,
        mask_latent: torch.Tensor | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not cfg.block_active[self.block_idx]:
            return x_l, x_g
        h_l, h_g = self.conv1(x_l, x_g, cfg, mask_latent=mask_latent, telemetry=telemetry)
        o_l, o_g = self.conv2(h_l, h_g, cfg, mask_latent=mask_latent, telemetry=telemetry)
        return o_l + x_l, o_g + x_g


class FoldedBigLama(nn.Module):
    """BN-folded Big-LaMa generator with exact FP32 parity and research hooks."""

    def __init__(self, sd: dict[str, torch.Tensor], cfg: SpectralConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SpectralConfig()

        # Encoder (down0..down3)
        self.down0 = nn.Conv2d(4, 64, 7, stride=1, padding=3, bias=True, padding_mode="reflect")
        self.down1 = nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=True, padding_mode="reflect")
        self.down2 = nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=True, padding_mode="reflect")
        self.down3 = nn.Conv2d(256, 512, 3, stride=2, padding=1, bias=True, padding_mode="reflect")

        with torch.no_grad():
            for mod, idx in ((self.down0, 1), (self.down1, 2), (self.down2, 3)):
                s, b = _bn_scale_shift(sd, f"model.{idx}.bn_l")
                wf, bf = _fold_conv_bn(sd[f"model.{idx}.ffc.convl2l.weight"], None, s, b)
                mod.weight.copy_(wf)
                mod.bias.copy_(bf)
            sl, bl = _bn_scale_shift(sd, "model.4.bn_l")
            sg, bg = _bn_scale_shift(sd, "model.4.bn_g")
            wl, b_l = _fold_conv_bn(sd["model.4.ffc.convl2l.weight"], None, sl, bl)
            wg, b_g = _fold_conv_bn(sd["model.4.ffc.convl2g.weight"], None, sg, bg)
            self.down3.weight.copy_(torch.cat([wl, wg], dim=0))
            self.down3.bias.copy_(torch.cat([b_l, b_g], dim=0))

        # 18 FFCResnetBlocks (36 FFC layers)
        self.blocks = nn.ModuleList([_FoldedFFCResBlock(sd, i) for i in range(18)])

        # Decoder (up0..up2 + out_conv)
        self.up0 = nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1, bias=True)
        self.up1 = nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1, bias=True)
        self.up2 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1, bias=True)
        self.out_conv = nn.Conv2d(64, 3, 7, stride=1, padding=3, bias=True, padding_mode="reflect")

        with torch.no_grad():
            for mod, c_idx, bn_idx in ((self.up0, 24, 25), (self.up1, 27, 28), (self.up2, 30, 31)):
                s, b = _bn_scale_shift(sd, f"model.{bn_idx}")
                wf, bf = _fold_conv_bn(
                    sd[f"model.{c_idx}.weight"], sd[f"model.{c_idx}.bias"], s, b, transposed=True
                )
                mod.weight.copy_(wf)
                mod.bias.copy_(bf)
            self.out_conv.weight.copy_(sd["model.34.weight"])
            self.out_conv.bias.copy_(sd["model.34.bias"])

        self.last_telemetry: dict[str, Any] = {}

    def forward(self, img: torch.Tensor, mask: torch.Tensor, cfg: SpectralConfig | None = None) -> torch.Tensor:
        active_cfg = cfg or self.cfg
        telemetry = {} if active_cfg.record_telemetry else None

        masked_img = img * (1.0 - mask)
        x = torch.cat([masked_img, mask], dim=1)

        mask_latent = (
            F.max_pool2d(mask.float(), kernel_size=8, stride=8)
            if active_cfg.spatial_conv_fn is not None
            else None
        )

        x = F.relu_(self.down0(x))
        x = F.relu_(self.down1(x))
        x = F.relu_(self.down2(x))
        x = F.relu_(self.down3(x))

        x_l = x[:, :128].contiguous()
        x_g = x[:, 128:].contiguous()

        for blk in self.blocks:
            x_l, x_g = blk(x_l, x_g, active_cfg, mask_latent=mask_latent, telemetry=telemetry)

        x = torch.cat([x_l, x_g], dim=1)
        x = F.relu_(self.up0(x))
        x = F.relu_(self.up1(x))
        x = F.relu_(self.up2(x))
        out = torch.sigmoid(self.out_conv(x))

        if telemetry is not None:
            self.last_telemetry = telemetry
        return out


def load_folded_big_lama(
    weights_path: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    channels_last: bool = False,
    cfg: SpectralConfig | None = None,
) -> FoldedBigLama:
    sd = load_raw_state_dict(weights_path)
    net = FoldedBigLama(sd, cfg=cfg).eval().to(device=device, dtype=dtype)
    if channels_last:
        net = net.to(memory_format=torch.channels_last)
    return net


class CudaGraphRunner:
    """Shape-cached CUDA Graph wrapper for zero-launch-overhead inference."""

    def __init__(self, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        self.fn = fn
        self._graphs: dict[tuple[tuple[int, ...], torch.dtype], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @torch.inference_mode()
    def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not img.is_cuda:
            return self.fn(img, mask)
        key = (tuple(img.shape), img.dtype)
        entry = self._graphs.get(key)
        if entry is None:
            s_img = img.clone()
            s_mask = mask.clone()
            # Warmup on side stream before capture
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _ = self.fn(s_img, s_mask)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                s_out = self.fn(s_img, s_mask)
            entry = (g, s_img, s_mask, s_out)
            self._graphs[key] = entry
        g, s_img, s_mask, s_out = entry
        s_img.copy_(img)
        s_mask.copy_(mask)
        g.replay()
        return s_out.clone()
