"""Mechanism-named BS-RoFormer architecture variants.

Each variant modifies the dual-path (time / frequency) backbone of ``BSRoformer``
while preserving the exact STFT / BandSplit / MaskEstimator / iSTFT interface:

- ``baseline``: Stock dual-path BS-RoFormer (6 time + 6 frequency transformers).
- ``conv_time``: Replaces all 6 time-axis transformers with gated depthwise
  temporal convolutions (k=31, dilation=(1,)).
- ``conv_time_d8``: Multi-scale dilated temporal convolutions (dilations=(1, 8))
  with gate dropout.
- ``conv_time_d16``: Multi-scale dilated temporal convolutions
  (dilations=(1, 4, 16)) with gate dropout.
- ``pool_kv``: Hybrid time axis — 4 temporal convolution layers + 2 four-frame
  K/V-pooled temporal attention layers (layers 0 and 4); frequency axis unchanged.
- ``static_stride`` (BS-BandMixFormer-PKV): ``pool_kv`` time axis + static
  per-head band mixing on frequency layers 0–2 (full-frame FFN) + 4-frame
  strided Q/K attention with narrow V and 4-frame block FFN on layers 3–5.
- ``hourglass``: Per-layer temporal stride/latent-band and frequency stride
  allocation (balanced profile).
- ``hourglass_fast``: Aggressive per-layer stride/latent-band allocation.
- ``patch_ffn``: ``pool_kv`` time axis with leaner gated temporal convolutions
  (mult=1.5, k=31) + full-frame static band mixing on layers 0–2 + single-BMM
  fused strided Q/K frequency attention on layers 3–5 + lossless temporal-patched
  ``PatchSwiGLU`` FFN across all layers (strides 1, 2, 2, 4, 4, 4).
- ``patch_ffn_fast``: Leaner ``patch_ffn`` profile with narrower conv/FFN/slow-attn
  widths for higher speedup at the same model ``dim``.
- ``patch_ffn_stream``: Streaming-capable low-lookahead (~0.37s) ``patch_ffn`` with
  8s sliding-window ``PooledKVAttention`` (``kv_window_tokens=172``,
  ``kv_lookahead_blocks=8``) and asymmetric temporal convolutions (``left=23, right=7``),
  preserving exact ``state_dict`` compatibility with ``patch_ffn`` and supporting
  L3-cache-resident ring-buffer streaming via :class:`StreamingRoformer`.
- ``patch_ffn_causal``: Strictly causal (zero lookahead beyond the 4-frame = 46.4 ms
  block) ``patch_ffn`` with 8s causal sliding-window ``PooledKVAttention`` and
  left-padded causal temporal convolutions (``left=30, right=0``).
"""

from __future__ import annotations

import copy
import math
import os
import re

import torch
import torch.nn.functional as F
from torch import nn

from .transformer import (
    FAST,
    FeedForward,
    RMSNorm,
    apply_rotary_emb_fast,
    cached_rotary_cos_sin,
    npu_rope,
    rotate_qk_fast_bnhd,
)

DEFAULT_BANDS = 62
STATIC_STRIDE_STATIC_LAYERS = 3
STATIC_STRIDE_FRAME_STRIDE = 4
STATIC_STRIDE_V_WIDTH = 128
POOL_KV_ATTENTION_LAYERS = (0, 4)

_CONV_TIME_SPECS: dict[str, dict[str, object]] = {
    "conv_time": {"dilations": (1,), "mult": 4, "gate_dropout": False},
    "conv_time_d8": {"dilations": (1, 8), "mult": 4, "gate_dropout": True},
    "conv_time_d16": {"dilations": (1, 4, 16), "mult": 4, "gate_dropout": True},
    "pool_kv": {"dilations": (1,), "mult": 4, "gate_dropout": False},
    "static_stride": {"dilations": (1,), "mult": 4, "gate_dropout": False},
    "hourglass": {"dilations": (1,), "mult": 4, "gate_dropout": False},
    "hourglass_fast": {"dilations": (1,), "mult": 4, "gate_dropout": False},
    "patch_ffn": {"dilations": (1,), "mult": 1.5, "gate_dropout": False},
    "patch_ffn_fast": {"dilations": (1,), "mult": 1.25, "gate_dropout": False},
    "patch_ffn_stream": {"dilations": (1,), "mult": 1.5, "gate_dropout": False},
    "patch_ffn_stream_s4": {"dilations": (1,), "mult": 1.5, "gate_dropout": False},
    "patch_ffn_stream_s4_k15": {"dilations": (1,), "mult": 1.5, "gate_dropout": False},
    "patch_ffn_causal": {"dilations": (1,), "mult": 1.5, "gate_dropout": False},
}

PATCH_FFN_PROFILES: dict[str, dict[str, object]] = {
    "patch_ffn": {
        "static_layers": STATIC_STRIDE_STATIC_LAYERS,
        "slow_head_ratio": 0.75,
        "slow_stride": STATIC_STRIDE_FRAME_STRIDE,
        "ffn_strides": (1, 2, 2, 4, 4, 4),
        "ffn_ratios": (7 / 6, 1.0, 1.0, 1.0, 1.0, 1.0),
    },
    "patch_ffn_fast": {
        "static_layers": STATIC_STRIDE_STATIC_LAYERS,
        "slow_head_ratio": 0.5,
        "slow_stride": STATIC_STRIDE_FRAME_STRIDE,
        "ffn_strides": (1, 2, 2, 4, 4, 4),
        "ffn_ratios": (1.0, 0.75, 0.75, 0.75, 0.75, 0.75),
    },
    "patch_ffn_stream": {
        "static_layers": STATIC_STRIDE_STATIC_LAYERS,
        "slow_head_ratio": 0.75,
        "slow_stride": STATIC_STRIDE_FRAME_STRIDE,
        "ffn_strides": (1, 2, 2, 4, 4, 4),
        "ffn_ratios": (7 / 6, 1.0, 1.0, 1.0, 1.0, 1.0),
        "conv_right_pad": 7,
        "kv_window_tokens": 172,
        "kv_lookahead_blocks": 8,
    },
    "patch_ffn_stream_s4": {
        # 2026-12-02 campaign production config (docs/07):
        # stride-4 FFN at L1/L2 (quality-preserving, +0.07 dB hotstart lineage),
        # kv69 inference window (+0.19 dB zero-shot free lunch at hop640),
        # tuned for hop=640 (kv 69 tokens ~= 4s physical window).
        "static_layers": STATIC_STRIDE_STATIC_LAYERS,
        "slow_head_ratio": 0.75,
        "slow_stride": STATIC_STRIDE_FRAME_STRIDE,
        "ffn_strides": (1, 4, 4, 4, 4, 4),
        "ffn_ratios": (7 / 6, 1.0, 1.0, 1.0, 1.0, 1.0),
        "conv_right_pad": 6,
        "kv_window_tokens": 69,
        "kv_lookahead_blocks": 6,
    },
    "patch_ffn_stream_s4_k15": {
        # same as stream_s4 plus temporal conv kernel 31 -> 15 (WSA 100ms receptive field,
        # probe cost -0.12 dB, saves ~half the DWConv taps)
        "static_layers": STATIC_STRIDE_STATIC_LAYERS,
        "slow_head_ratio": 0.75,
        "slow_stride": STATIC_STRIDE_FRAME_STRIDE,
        "ffn_strides": (1, 4, 4, 4, 4, 4),
        "ffn_ratios": (7 / 6, 1.0, 1.0, 1.0, 1.0, 1.0),
        "conv_right_pad": 6,
        "kv_window_tokens": 69,
        "kv_lookahead_blocks": 6,
        "conv_k": 15,
    },
    "patch_ffn_causal": {
        "static_layers": STATIC_STRIDE_STATIC_LAYERS,
        "slow_head_ratio": 0.75,
        "slow_stride": STATIC_STRIDE_FRAME_STRIDE,
        "ffn_strides": (1, 2, 2, 4, 4, 4),
        "ffn_ratios": (7 / 6, 1.0, 1.0, 1.0, 1.0, 1.0),
        "conv_right_pad": 0,
        "kv_window_tokens": 172,
        "kv_lookahead_blocks": 0,
    },
}

HOURGLASS_PROFILES: dict[str, dict[str, object]] = {
    "hourglass": {
        "time_cfg": (
            ("pkv", 4, 4, 16),
            ("conv", 1, 31, DEFAULT_BANDS),
            ("conv", 2, 15, 32),
            ("conv", 4, 9, 32),
            ("pkv", 2, 4, DEFAULT_BANDS),
            ("conv", 2, 15, 32),
        ),
        "freq_attn_stride": (4, 4, 2, 4, 4, 2),
        "freq_ffn_stride": (1, 2, 4, 4, 4, 4),
        "v_width": STATIC_STRIDE_V_WIDTH,
    },
    "hourglass_fast": {
        "time_cfg": (
            ("pkv", 4, 4, 16),
            ("conv", 1, 31, DEFAULT_BANDS),
            ("conv", 2, 15, 32),
            ("conv", 4, 9, 32),
            ("pkv", 2, 4, DEFAULT_BANDS),
            ("conv", 4, 9, 32),
        ),
        "freq_attn_stride": (4, 4, 4, 4, 4, 4),
        "freq_ffn_stride": (1, 4, 4, 4, 4, 4),
        "v_width": STATIC_STRIDE_V_WIDTH,
    },
}

ROFORMER_VARIANTS = frozenset({"baseline", *_CONV_TIME_SPECS.keys()})

_VARIANT_DISPLAY_ALIASES: dict[str, str] = {
    "baseline": "baseline",
    "convtime": "conv_time",
    "conv_time": "conv_time",
    "convtimed8": "conv_time_d8",
    "conv_time_d8": "conv_time_d8",
    "convtimed16": "conv_time_d16",
    "conv_time_d16": "conv_time_d16",
    "poolkv": "pool_kv",
    "pool_kv": "pool_kv",
    "staticstride": "static_stride",
    "static_stride": "static_stride",
    "bsbandmixformerpkv": "static_stride",
    "bs_bandmixformer_pkv": "static_stride",
    "hourglass": "hourglass",
    "hourglassfast": "hourglass_fast",
    "hourglass_fast": "hourglass_fast",
    "patchffn": "patch_ffn",
    "patch_ffn": "patch_ffn",
    "patchffnfast": "patch_ffn_fast",
    "patch_ffn_fast": "patch_ffn_fast",
    "patchffnstream": "patch_ffn_stream",
    "patchffnstream_s4": "patch_ffn_stream_s4",
    "patchffnstreams4": "patch_ffn_stream_s4",
    "patch_ffn_stream_s4": "patch_ffn_stream_s4",
    "patchffnstream_s4_k15": "patch_ffn_stream_s4_k15",
    "patchffnstreams4k15": "patch_ffn_stream_s4_k15",
    "patch_ffn_stream_s4_k15": "patch_ffn_stream_s4_k15",
    "patch_ffn_stream": "patch_ffn_stream",
    "patchffnstreamla32": "patch_ffn_stream",
    "patch_ffn_stream_la32": "patch_ffn_stream",
    "patchffncausal": "patch_ffn_causal",
    "patch_ffn_causal": "patch_ffn_causal",
    "patchffnstreamcausal": "patch_ffn_causal",
    "patch_ffn_stream_causal": "patch_ffn_causal",
}


def normalize_roformer_variant(variant: str | None) -> str:
    """Normalize a mechanism-based variant name to its canonical snake_case key."""
    if variant is None:
        return "baseline"
    raw = str(variant).strip()
    if not raw:
        return "baseline"
    key = re.sub(r"[-\s]+", "_", raw).lower()
    if key in _VARIANT_DISPLAY_ALIASES:
        return _VARIANT_DISPLAY_ALIASES[key]
    compact = key.replace("_", "")
    if compact in _VARIANT_DISPLAY_ALIASES:
        return _VARIANT_DISPLAY_ALIASES[compact]
    raise ValueError(
        f"Unsupported BS-RoFormer variant {variant!r}; expected one of: {', '.join(sorted(ROFORMER_VARIANTS))}"
    )


_EXPAND_INDEX_CACHE: dict[tuple[int, int, str, int | None], torch.Tensor] = {}
_CENTERS_CACHE: dict[tuple[int, int, str, int | None], torch.Tensor] = {}
_NPU_DWCONV_DIAG_CACHE: dict[tuple[int, int, int, str, int | None], torch.Tensor] = {}


def _npu_env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "no")


def _get_npu_diag_idx(frames: int, k: int, dilation: int, device: torch.device) -> torch.Tensor:
    key = (frames, k, dilation, device.type, device.index)
    idx = _NPU_DWCONV_DIAG_CACHE.get(key)
    if idx is None or idx.device != device:
        idx = (
            torch.arange(frames, device=device)[:, None]
            + torch.arange(k, device=device)[None, :] * dilation
        ).contiguous()
        if len(_NPU_DWCONV_DIAG_CACHE) > 32:
            _NPU_DWCONV_DIAG_CACHE.clear()
        _NPU_DWCONV_DIAG_CACHE[key] = idx
    return idx


class _FastNPUDWConv1d(torch.autograd.Function):
    """Depthwise 1-D temporal conv on Ascend NPU using Conv2d fwd/dX + Cube-Core BMM diagonal dW."""

    @staticmethod
    def forward(ctx, x_nchw: torch.Tensor, weight_1d: torch.Tensor, bias: torch.Tensor | None, dilation: int):
        channels, _, kernel_size = weight_1d.shape
        pad = dilation * (kernel_size // 2)
        y = F.conv2d(x_nchw, weight_1d.unsqueeze(2), bias, padding=(0, pad), dilation=(1, dilation), groups=channels)
        ctx.save_for_backward(x_nchw, weight_1d)
        ctx.dilation = dilation
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_nchw, weight_1d = ctx.saved_tensors
        batch, channels, bands, frames = x_nchw.shape
        _, _, kernel_size = weight_1d.shape
        dilation = ctx.dilation
        pad = dilation * (kernel_size // 2)
        dy = dy.contiguous()
        dx = F.conv2d(
            dy,
            weight_1d.flip(-1).unsqueeze(2),
            None,
            padding=(0, pad),
            dilation=(1, dilation),
            groups=channels,
        )
        if frames <= 1024:
            xp = F.pad(x_nchw, (pad, pad)).permute(1, 0, 2, 3).reshape(channels, batch * bands, frames + 2 * pad)
            dy_c = dy.permute(1, 3, 0, 2).reshape(channels, frames, batch * bands)
            gram = torch.bmm(dy_c, xp.to(dy_c.dtype))
            diag_idx = _get_npu_diag_idx(frames, kernel_size, dilation, x_nchw.device)
            dw = (
                gram.gather(2, diag_idx.unsqueeze(0).expand(channels, -1, -1))
                .sum(dim=1, dtype=torch.float32)
                .unsqueeze(1)
                .to(weight_1d.dtype)
            )
        else:
            dw = torch.ops.aten.convolution_backward(
                dy,
                x_nchw,
                weight_1d.unsqueeze(2),
                [channels],
                [1, 1],
                [0, pad],
                [1, dilation],
                False,
                [0, 0],
                channels,
                [False, True, False],
            )[1].squeeze(2)
        db = dy.sum(dim=(0, 2, 3), dtype=torch.float32).to(weight_1d.dtype) if ctx.has_bias else None
        return dx, dw, db, None


class _FastNPUAsymDWConv1d(torch.autograd.Function):
    """Asymmetric / causal depthwise Conv1d (left_pad, right_pad) with Cube-Core BMM dW on Ascend NPU."""

    @staticmethod
    def forward(
        ctx,
        x_bcf_t: torch.Tensor,
        weight_1d: torch.Tensor,
        bias: torch.Tensor | None,
        left_pad: int,
        right_pad: int,
    ):
        # Input layout: (B, C, F, T) to match _FastNPUDWConv1d; flatten (B, F) -> N for 1-D conv.
        b, c, f_b, frames = x_bcf_t.shape
        x_nct = x_bcf_t.permute(0, 2, 1, 3).reshape(b * f_b, c, frames)
        x_pad = F.pad(x_nct, (left_pad, right_pad))
        y_nct = F.conv2d(
            x_pad.unsqueeze(2),
            weight_1d.unsqueeze(2),
            bias,
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=c,
        ).squeeze(2)
        ctx.save_for_backward(x_pad, weight_1d)
        ctx.has_bias = bias is not None
        ctx.meta = (b, c, f_b, frames, left_pad, int(weight_1d.shape[-1]))
        return y_nct.reshape(b, f_b, c, frames).permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_pad, weight_1d = ctx.saved_tensors
        b, c, f_b, frames, left_pad, k = ctx.meta
        dy = grad_out.permute(0, 2, 1, 3).reshape(b * f_b, c, frames).contiguous()
        dx_pad = F.conv_transpose2d(
            dy.unsqueeze(2),
            weight_1d.unsqueeze(2),
            None,
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=c,
        ).squeeze(2)
        dx = dx_pad[:, :, left_pad : left_pad + frames].reshape(b, f_b, c, frames).permute(0, 2, 1, 3).contiguous()

        x_u = x_pad.unfold(-1, frames, 1).permute(1, 2, 0, 3).reshape(c, k, b * f_b * frames)
        dy_c = dy.permute(1, 0, 2).reshape(c, b * f_b * frames, 1)
        dw = torch.bmm(x_u.to(dy_c.dtype), dy_c).reshape(c, 1, k).to(weight_1d.dtype)
        db = dy.sum(dim=(0, 2), dtype=torch.float32).to(weight_1d.dtype) if ctx.has_bias else None
        return dx, dw, db, None, None


_SLIDING_MASK_CACHE: dict[tuple[int, int, int, int, int, str, int | None], torch.Tensor] = {}


def _get_sliding_window_mask(
    frames: int,
    tp: int,
    stride: int,
    kv_window: int,
    lookahead_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    key = (frames, tp, stride, kv_window, lookahead_blocks, device.type, device.index)
    mask = _SLIDING_MASK_CACHE.get(key)
    if mask is None or mask.device != device:
        bq = (torch.arange(frames, device=device) // stride)[:, None]
        jk = torch.arange(tp, device=device)[None, :]
        mask = ((jk <= bq + lookahead_blocks) & (jk > bq - kv_window)).contiguous()
        if len(_SLIDING_MASK_CACHE) > 32:
            _SLIDING_MASK_CACHE.clear()
        _SLIDING_MASK_CACHE[key] = mask
    return mask


def _exact_ceil_pool_t(x: torch.Tensor, stride: int) -> torch.Tensor:
    """Exact ``avg_pool1d(..., ceil_mode=True)`` along dim 1 of ``(N, T, D)`` without transposes or AvgPoolV2Grad."""
    if stride <= 1:
        return x
    n, frames, dim = x.shape
    rem = frames % stride
    if rem == 0:
        return x.reshape(n, frames // stride, stride, dim).sum(dim=2) * (1.0 / stride)
    full = frames - rem
    main = x[:, :full].reshape(n, full // stride, stride, dim).sum(dim=2) * (1.0 / stride)
    tail = x[:, full:].sum(dim=1, keepdim=True) * (1.0 / rem)
    return torch.cat((main, tail), dim=1)


def _conv_forward_ntc(conv: nn.Conv1d, x_ntc: torch.Tensor) -> torch.Tensor:
    """Depthwise Conv1d on ``(N, T, C)`` using zero-copy channels_last on x86 oneDNN/MKL-DNN CPU."""
    if (
        x_ntc.device.type == "cpu"
        and FAST.get("conv2d_cl", True)
        and torch.backends.mkldnn.is_available()
        and conv.groups == conv.in_channels
    ):
        # Contiguous (N, T, C) viewed as (N, C, 1, T) is already channels_last with zero copy.
        x_cl = x_ntc.contiguous().unsqueeze(1).permute(0, 3, 1, 2)
        y_cl = F.conv2d(
            x_cl,
            conv.weight.unsqueeze(2),
            conv.bias,
            padding=(0, conv.padding[0]),
            dilation=(1, conv.dilation[0]),
            groups=conv.groups,
        )
        return y_cl.squeeze(2).transpose(1, 2)
    if (
        not torch.is_grad_enabled()
        and x_ntc.device.type == "cpu"
        and conv.groups == conv.in_channels
        and conv.dilation == (1,)
        and conv.padding == (0,)
        and conv.stride == (1,)
    ):
        # Non-oneDNN CPU inference fallback (e.g. Apple Silicon ARM): avoid PyTorch's
        # per-group scalar _slow_conv2d_forward and NCHW<->NTC transposes.
        k = conv.kernel_size[0]
        t_out = x_ntc.shape[1] - k + 1
        w = conv.weight.squeeze(1)
        out = x_ntc[:, :t_out] * w[:, 0]
        for j in range(1, k):
            out.addcmul_(x_ntc[:, j : j + t_out], w[:, j])
        if conv.bias is not None:
            out.add_(conv.bias)
        return out
    return conv(x_ntc.transpose(1, 2).contiguous()).transpose(1, 2)


def _conv_forward(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    """Depthwise Conv1d on ``(N, C, T)`` using 2-D channels_last on x86 oneDNN/MKL-DNN CPU."""
    if (
        x.device.type != "cpu"
        or not FAST.get("conv2d_cl", True)
        or not torch.backends.mkldnn.is_available()
        or conv.groups != conv.in_channels
    ):
        return conv(x)
    y = F.conv2d(
        x.unsqueeze(2).contiguous(memory_format=torch.channels_last),
        conv.weight.unsqueeze(2),
        conv.bias,
        padding=(0, conv.padding[0]),
        dilation=(1, conv.dilation[0]),
        groups=conv.groups,
    )
    return y.squeeze(2)


def block_mean(x: torch.Tensor, stride: int) -> torch.Tensor:
    """Mean over successive ``stride``-frame blocks along dim 1; partial trailing blocks repeat the last frame."""
    if stride <= 1:
        return x
    frames = x.shape[1]
    blocks = -(-frames // stride)
    if blocks * stride != frames:
        x = torch.cat([x, x[:, -1:].expand(x.shape[0], blocks * stride - frames, *x.shape[2:])], 1)
    # Multiply by reciprocal instead of .mean() to avoid fp32 ReduceMean+RealDiv on Ascend NPU.
    return x.reshape(x.shape[0], blocks, stride, *x.shape[2:]).sum(2) * (1.0 / stride)


def expand_blocks(out: torch.Tensor, stride: int, frames: int) -> torch.Tensor:
    """Broadcast block-rate tensor ``out`` back to ``frames`` via a single ``index_select`` gather."""
    if stride <= 1:
        return out
    key = (frames, stride, out.device.type, out.device.index)
    idx = _EXPAND_INDEX_CACHE.get(key)
    if idx is None or idx.device != out.device:
        idx = torch.arange(frames, device=out.device) // stride
        if len(_EXPAND_INDEX_CACHE) > 32:
            _EXPAND_INDEX_CACHE.clear()
        _EXPAND_INDEX_CACHE[key] = idx
    return out.index_select(1, idx)


def _block_centers(frames: int, stride: int, device: torch.device) -> torch.Tensor:
    key = (frames, stride, device.type, device.index)
    cached = _CENTERS_CACHE.get(key)
    if cached is None or cached.device != device:
        starts = torch.arange(0, frames, stride, device=device)
        cached = starts + ((frames - starts).clamp(max=stride) - 1) // 2
        if len(_CENTERS_CACHE) > 32:
            _CENTERS_CACHE.clear()
        _CENTERS_CACHE[key] = cached
    return cached


class TemporalConvBlock(nn.Module):
    """Gated multi-scale depthwise temporal convolution block (SwiGLU gate + parallel DWConv1d)."""

    def __init__(
        self,
        dim: int,
        mult: float = 4,
        dilations: tuple[int, ...] = (1,),
        k: int = 31,
        dropout: float = 0.0,
        gate_dropout: bool = False,
        gate_first: bool = False,
        right_pad: int | None = None,
    ):
        super().__init__()
        raw_h = int(round(dim * mult / 2))
        h = max(1, int(round(raw_h / 16) * 16) if dim >= 32 and mult != int(mult) else raw_h)
        self.proj_in = nn.Linear(dim, h * 2)
        if right_pad is not None:
            if tuple(dilations) != (1,):
                raise ValueError(f"Asymmetric right_pad={right_pad} only supports dilations=(1,), got {dilations}")
            if not (0 <= right_pad <= k - 1):
                raise ValueError(f"right_pad must be in [0, {k - 1}], got {right_pad}")
            self.left_pad: int | None = k - 1 - right_pad
            self.right_pad: int | None = right_pad
            self.convs = nn.ModuleList([nn.Conv1d(h, h, k, padding=0, dilation=1, groups=h)])
        else:
            self.left_pad = None
            self.right_pad = None
            self.convs = nn.ModuleList(
                nn.Conv1d(h, h, k, padding=(k // 2) * d, dilation=d, groups=h) for d in dilations
            )
        self.proj_out = nn.Linear(h, dim)
        self.drop = nn.Dropout(dropout)
        self.gate_drop = nn.Dropout(dropout) if gate_dropout else nn.Identity()
        self.dilations = tuple(dilations)
        self.k = k
        self.mult = mult
        self.swiglu = True
        self.gate_first = gate_first

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, f, d)
        b, t, f, d = x.shape
        proj = self.proj_in(x)
        if self.gate_first and x.device.type == "npu" and _npu_env_enabled("PYMSS_NPU_SWIGLU"):
            import torch_npu
            g = self.gate_drop(torch_npu.npu_swiglu(proj, dim=-1))
        elif self.gate_first:
            u, v = proj.chunk(2, dim=-1)
            gated = F.silu(u).mul_(v) if not torch.is_grad_enabled() else F.silu(u) * v
            g = self.gate_drop(gated)
        else:
            u, v = proj.chunk(2, dim=-1)
            gated = F.silu(v).mul_(u) if not torch.is_grad_enabled() else u * F.silu(v)
            g = self.gate_drop(gated)
        if x.device.type == "npu" and _npu_env_enabled("PYMSS_NPU_FAST_DWCONV"):
            y = g.permute(0, 3, 2, 1).contiguous()
            acc = None
            for conv in self.convs:
                w = conv.weight if conv.weight.dtype == y.dtype else conv.weight.to(dtype=y.dtype)
                bi = None if conv.bias is None else (conv.bias if conv.bias.dtype == y.dtype else conv.bias.to(dtype=y.dtype))
                if self.right_pad is not None:
                    out_c = _FastNPUAsymDWConv1d.apply(y, w, bi, self.left_pad, self.right_pad)
                else:
                    out_c = _FastNPUDWConv1d.apply(y, w, bi, conv.dilation[0])
                acc = out_c if acc is None else acc + out_c
            return self.drop(self.proj_out(acc.permute(0, 3, 2, 1)))
        hid = g.shape[-1]
        gc_ntc = g.transpose(1, 2).reshape(b * f, t, hid)  # (b*f, t, hid)
        if self.right_pad is not None:
            gc_ntc = F.pad(gc_ntc, (0, 0, self.left_pad, self.right_pad))
        h_ntc = _conv_forward_ntc(self.convs[0], gc_ntc)
        for c in self.convs[1:]:
            h_ntc = h_ntc + _conv_forward_ntc(c, gc_ntc)
        o = self.proj_out(h_ntc)  # single GEMM (b*f*t, hid) @ (hid, d)
        return self.drop(o.reshape(b, f, t, d).transpose(1, 2).contiguous())


class PooledKVAttention(nn.Module):
    """Temporal attention with framewise queries and ``stride``-frame K/V pooling."""

    def __init__(
        self,
        dim: int,
        rotary: nn.Module,
        dropout: float,
        head_dim: int = 64,
        heads: int = 2,
        stride: int = 4,
        kv_window_tokens: int | None = None,
        kv_lookahead_blocks: int | None = None,
    ):
        super().__init__()
        self.heads, self.head_dim, self.stride = heads, head_dim, stride
        self.kv_window_tokens = kv_window_tokens
        self.kv_lookahead_blocks = 0 if kv_lookahead_blocks is None else int(kv_lookahead_blocks)
        width = heads * head_dim
        self.query = nn.Linear(dim, width)
        self.key_value = nn.Linear(dim, 2 * width)
        self.gates = nn.Linear(dim, heads)
        self.output = nn.Linear(width, dim)
        self.rotary = rotary
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, f, d)
        batch, frames, bands, dim = x.shape
        x = x.transpose(1, 2).reshape(batch * bands, frames, dim)
        stride = self.stride
        pooled = _exact_ceil_pool_t(x, stride)
        query = self.query(x).unflatten(-1, (self.heads, self.head_dim))
        key, value = self.key_value(pooled).unflatten(-1, (2, self.heads, self.head_dim)).unbind(-3)

        centers = _block_centers(frames, stride, x.device)
        q_rot = npu_rope(self.rotary, query, frames)
        if q_rot is not None:
            query = q_rot.transpose(1, 2)
            key = npu_rope(self.rotary, key, frames, centers).transpose(1, 2)
        else:
            cos, sin = cached_rotary_cos_sin(self.rotary, frames, query.device, query.dtype)
            query = apply_rotary_emb_fast(cos, sin, query).transpose(1, 2)
            key = apply_rotary_emb_fast(cos.index_select(1, centers), sin.index_select(1, centers), key).transpose(1, 2)
        value = value.transpose(1, 2).contiguous()
        attn_mask = None
        if self.kv_window_tokens is not None:
            attn_mask = _get_sliding_window_mask(
                frames, pooled.shape[1], stride, self.kv_window_tokens, self.kv_lookahead_blocks, x.device
            )
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2) * self.gates(x).sigmoid().unsqueeze(-1)
        return self.output(out.flatten(-2)).reshape(batch, bands, frames, dim).transpose(1, 2).contiguous()


class StaticBandMixer(nn.Module):
    """Content-independent per-head static band mixing matrix with input-dependent output gating."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dropout: float = 0.0,
        norm: nn.Module | None = None,
        num_bands: int = DEFAULT_BANDS,
        v_width: int | None = None,
    ):
        super().__init__()
        self.heads = heads
        vw = dim if v_width is None else int(v_width)
        if vw % heads != 0:
            raise ValueError(f"StaticBandMixer v_width ({vw}) must be divisible by heads ({heads})")
        self.v_width = vw
        self.norm = RMSNorm(dim) if norm is None else norm
        self.to_v = nn.Linear(dim, vw, bias=False)
        self.weight = nn.Parameter(
            torch.eye(num_bands).repeat(heads, 1, 1) + torch.randn(heads, num_bands, num_bands) / math.sqrt(2 * num_bands)
        )
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(vw, dim, bias=False), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def set_cuda_attention_backend(self, backend=None):
        pass

    def set_mps_attention_backend(self, backend=None, min_tokens=128):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (..., band, dim)
        y = self.norm(x)
        h, bands = self.heads, y.shape[-2]
        c = self.v_width // h
        lead = y.shape[:-2]
        flat = math.prod(lead) if lead else 1
        v = self.to_v(y).reshape(flat, bands, h, c).permute(2, 1, 0, 3).reshape(h, bands, flat * c)
        z = torch.bmm(self.weight, v).reshape(h, bands, flat, c).permute(2, 1, 0, 3)
        if self.training and self.drop.p:
            z = self.drop(z)
        gates = self.to_gates(y).reshape(flat, bands, h)
        gates = gates.sigmoid_() if not torch.is_grad_enabled() else gates.sigmoid()
        z = z * gates.unsqueeze(-1)
        return self.to_out(z.reshape(*lead, bands, self.v_width))


class SlowBandAttention(nn.Module):
    """Per-band dynamic attention with block-pooled Q/K routing and full-frame narrow V."""

    def __init__(self, dim: int, heads: int, dim_head: int, v_width: int, stride: int, dropout: float = 0.0, rotary_embed: nn.Module | None = None, norm: nn.Module | None = None):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.v_dim = v_width // heads
        self.stride = stride
        self.rotary_embed = rotary_embed
        self.dropout = dropout
        self.norm = RMSNorm(dim) if norm is None else norm
        self.to_qk = nn.Linear(dim, 2 * heads * dim_head, bias=False)
        self.to_v = nn.Linear(dim, v_width, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(v_width, dim, bias=False), nn.Dropout(dropout))

    def set_cuda_attention_backend(self, backend=None):
        pass

    def set_mps_attention_backend(self, backend=None, min_tokens=128):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, band, dim)
        b, t, f, _ = x.shape
        h, dh, dv, s = self.heads, self.dim_head, self.v_dim, self.stride
        y = self.norm(x)
        pooled = self.norm(block_mean(x, s))
        q, k = self.to_qk(pooled).view(b, pooled.shape[1], f, 2, h, dh).unbind(3)
        if self.rotary_embed is not None:
            q, k = rotate_qk_fast_bnhd(self.rotary_embed, q.flatten(0, 1), k.flatten(0, 1))
        blocks = pooled.shape[1]
        if FAST["band_bmm"] and s * dv == dh:
            # When folded value width s*dv matches Q/K head_dim dh, route through Flash/SDPA directly
            # (zero materialized f x f attention matrix, 5.6e-8 exact parity).
            q_sdpa = q.view(b * blocks, f, h, dh).transpose(1, 2)
            k_sdpa = k.view(b * blocks, f, h, dh).transpose(1, 2)
            v = self.to_v(y)
            if blocks * s != t:
                v = torch.cat([v, v[:, -1:].expand(-1, blocks * s - t, -1, -1)], 1)
            vf = v.reshape(b * blocks, s, f, h, dv).permute(0, 3, 2, 1, 4).reshape(b * blocks, h, f, s * dv)
            out = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, vf, dropout_p=self.dropout if self.training else 0.0
            )
            out = out.reshape(b, blocks, h, f, s, dv).permute(0, 1, 4, 3, 2, 5).reshape(b, blocks * s, f, h, dv)[:, :t]
            gates = self.to_gates(y)
            gates = gates.sigmoid_() if not torch.is_grad_enabled() else gates.sigmoid()
            out = out * gates.unsqueeze(-1)
            return self.to_out(out.flatten(-2))
        q = q.view(b, -1, f, h, dh).permute(0, 3, 1, 2, 4)
        k = k.view(b, -1, f, h, dh).permute(0, 3, 1, 2, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) * (dh ** -0.5), -1)
        if self.training and self.dropout:
            a = F.dropout(a, self.dropout)
        v = self.to_v(y).view(b, t, f, h, dv).permute(0, 3, 1, 2, 4)
        if blocks * s != t:
            v = torch.cat([v, v[:, :, -1:].expand(-1, -1, blocks * s - t, -1, -1)], 2)
        if FAST["band_bmm"]:
            # Fold stride `s` alongside `dv` so ONE batched matmul computes all `s` frames simultaneously
            # (bitwise equivalent to s separate bmms, with 4x fewer kernel launches and attention-matrix reads).
            vf = v.reshape(b, h, blocks, s, f, dv).permute(0, 1, 2, 4, 3, 5).reshape(b * h * blocks, f, s * dv)
            ab = a.reshape(b * h * blocks, f, f)
            out = torch.bmm(ab, vf).reshape(b, h, blocks, f, s, dv).permute(0, 1, 2, 4, 3, 5).flatten(2, 3)[:, :, :t]
        else:
            out = (a.unsqueeze(3) @ v.reshape(b, h, blocks, s, f, dv)).flatten(2, 3)[:, :, :t]
        out = out.permute(0, 2, 3, 1, 4) * self.to_gates(y).sigmoid().unsqueeze(-1)
        return self.to_out(out.flatten(-2))


class BlockFeedForward(nn.Module):
    """FeedForward evaluated on block-mean tokens and broadcast back to full frame rate."""

    def __init__(self, feedforward: FeedForward, stride: int):
        super().__init__()
        self.net = feedforward.net
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, band, dim)
        out = self.net(block_mean(x, self.stride))
        return expand_blocks(out, self.stride, x.shape[1])


def _patch_ffn_hidden(dim: int, ratio: float) -> int:
    raw = max(1, int(round(dim * ratio)))
    return max(16, int(round(raw / 16) * 16)) if dim >= 32 else raw


class PatchSwiGLU(nn.Module):
    """Lossless temporal-patched SwiGLU FFN: packs ``stride`` frames into channels instead of avg_pool+broadcast."""

    def __init__(self, dim: int, stride: int = 1, hidden: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.stride = int(stride)
        self.hidden = int(hidden if hidden is not None else dim)
        self.norm = RMSNorm(dim)
        width = dim * self.stride
        self.w12 = nn.Linear(width, self.hidden * 2, bias=False)
        self.w3 = nn.Linear(self.hidden, width, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, band, dim)
        y = self.norm(x)
        use_npu_swiglu = x.device.type == "npu" and _npu_env_enabled("PYMSS_NPU_SWIGLU")
        if self.stride == 1:
            if use_npu_swiglu:
                import torch_npu
                return self.drop(self.w3(torch_npu.npu_swiglu(self.w12(y), dim=-1)))
            u, v = self.w12(y).chunk(2, dim=-1)
            gated = F.silu(u).mul_(v) if not torch.is_grad_enabled() else F.silu(u) * v
            return self.drop(self.w3(gated))
        b, t, f, d = y.shape
        s = self.stride
        pad_t = (-t) % s
        if pad_t:
            y = F.pad(y, (0, 0, 0, 0, 0, pad_t))
        tp = y.shape[1]
        tb = tp // s
        packed = y.view(b, tb, s, f, d).transpose(2, 3).reshape(b, tb, f, s * d)
        if use_npu_swiglu:
            import torch_npu
            gated = torch_npu.npu_swiglu(self.w12(packed), dim=-1)
        else:
            u, v = self.w12(packed).chunk(2, dim=-1)
            gated = F.silu(u).mul_(v) if not torch.is_grad_enabled() else F.silu(u) * v
        out = self.drop(self.w3(gated))
        out = out.view(b, tb, f, s, d).transpose(2, 3).reshape(b, tp, f, d)
        return out[:, :t] if pad_t else out


class StridedLatentTemporalConv(nn.Module):
    """TemporalConvBlock running at block-pooled frame rate ``stride`` and optional ``bands_r`` latent bands."""

    def __init__(
        self,
        dim: int,
        stride: int = 2,
        k: int = 15,
        bands_r: int = 32,
        num_bands: int = DEFAULT_BANDS,
        mult: int = 4,
        dilations: tuple[int, ...] = (1,),
        dropout: float = 0.0,
        gate_dropout: bool = False,
    ):
        super().__init__()
        self.stride = stride
        self.k = k
        self.bands_r = bands_r
        self.msc = TemporalConvBlock(dim=dim, mult=mult, dilations=dilations, k=k, dropout=dropout, gate_dropout=gate_dropout)
        if bands_r < num_bands:
            q = torch.empty(bands_r, num_bands)
            nn.init.orthogonal_(q)
            self.band_down = nn.Parameter(q.clone())
            self.band_up = nn.Parameter(q.T.contiguous())
        else:
            self.band_down = None
            self.band_up = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, band, dim)
        t = x.shape[1]
        z = block_mean(x, self.stride) if self.stride > 1 else x
        if self.band_down is not None:
            z = torch.matmul(self.band_down, z)
        z = self.msc(z)
        if self.band_up is not None:
            z = torch.matmul(self.band_up, z)
        if self.stride > 1:
            z = expand_blocks(z, self.stride, t)
        return z


class StridedPooledKVAttention(nn.Module):
    """Temporal attention with query stride ``q_stride``, K/V stride ``kv_stride``, and optional ``bands_r`` latent bands."""

    def __init__(self, dim: int, rotary: nn.Module, dropout: float, q_stride: int = 2, kv_stride: int = 4, bands_r: int = DEFAULT_BANDS, num_bands: int = DEFAULT_BANDS, head_dim: int = 64, heads: int = 2):
        super().__init__()
        width = heads * head_dim
        self.heads, self.head_dim = heads, head_dim
        self.q_stride = q_stride
        self.kv_stride = kv_stride
        self.bands_r = bands_r
        self.query = nn.Linear(dim, width)
        self.key_value = nn.Linear(dim, 2 * width)
        self.gates = nn.Linear(dim, self.heads)
        self.output = nn.Linear(width, dim)
        self.rotary = rotary
        self.dropout = dropout
        if bands_r < num_bands:
            q = torch.empty(bands_r, num_bands)
            nn.init.orthogonal_(q)
            self.band_down = nn.Parameter(q.clone())
            self.band_up = nn.Parameter(q.T.contiguous())
        else:
            self.band_down = None
            self.band_up = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, band, dim)
        b, frames, bands, dim = x.shape
        qs, kvs = self.q_stride, self.kv_stride
        xq = block_mean(x, qs) if qs > 1 else x
        if self.band_down is not None:
            xq = torch.matmul(self.band_down, xq)
        if kvs == qs:
            xkv = xq
        else:
            xkv = block_mean(x, kvs)
            if self.band_down is not None:
                xkv = torch.matmul(self.band_down, xkv)
        r_bands = xq.shape[2]
        tq, tkv = xq.shape[1], xkv.shape[1]
        xq_f = xq.transpose(1, 2).reshape(b * r_bands, tq, dim)
        xkv_f = xkv.transpose(1, 2).reshape(b * r_bands, tkv, dim)

        query = self.query(xq_f).unflatten(-1, (self.heads, self.head_dim))
        key, value = self.key_value(xkv_f).unflatten(-1, (2, self.heads, self.head_dim)).unbind(-3)

        q_pos = _block_centers(frames, qs, x.device)
        kv_pos = q_pos if kvs == qs else _block_centers(frames, kvs, x.device)
        q_rot = npu_rope(self.rotary, query, frames, q_pos)
        if q_rot is not None:
            query = q_rot.transpose(1, 2)
            key = npu_rope(self.rotary, key, frames, kv_pos).transpose(1, 2)
        else:
            cos, sin = cached_rotary_cos_sin(self.rotary, frames, query.device, query.dtype)
            query = apply_rotary_emb_fast(cos.index_select(1, q_pos), sin.index_select(1, q_pos), query).transpose(1, 2)
            key = apply_rotary_emb_fast(cos.index_select(1, kv_pos), sin.index_select(1, kv_pos), key).transpose(1, 2)
        value = value.transpose(1, 2).contiguous()

        out = F.scaled_dot_product_attention(query, key, value, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2) * self.gates(xq_f).sigmoid().unsqueeze(-1)
        out = self.output(out.flatten(-2)).reshape(b, r_bands, tq, dim).transpose(1, 2).contiguous()
        if self.band_up is not None:
            out = torch.matmul(self.band_up, out)
        if qs > 1:
            out = expand_blocks(out, qs, frames)
        return out


class BlockStaticBandMixer(nn.Module):
    """StaticBandMixer evaluated once per ``stride``-frame block and broadcast back."""

    def __init__(self, dim: int, heads: int, stride: int, dropout: float = 0.0, norm: nn.Module | None = None, num_bands: int = DEFAULT_BANDS):
        super().__init__()
        self.mixer = StaticBandMixer(dim, heads, dropout=dropout, norm=norm, num_bands=num_bands)
        self.stride = stride

    def set_cuda_attention_backend(self, backend=None):
        pass

    def set_mps_attention_backend(self, backend=None, min_tokens=128):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, band, dim)
        if self.stride <= 1:
            return self.mixer(x)
        out = self.mixer(block_mean(x, self.stride))
        return expand_blocks(out, self.stride, x.shape[1])


class BlockSlowBandAttention(nn.Module):
    """Band-axis attention evaluated once per ``stride``-frame block (Q/K/V/gates/out all at block rate)."""

    def __init__(self, dim: int, heads: int, dim_head: int, v_width: int, stride: int, dropout: float = 0.0, rotary_embed: nn.Module | None = None, norm: nn.Module | None = None):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.v_dim = v_width // heads
        self.stride = stride
        self.rotary_embed = rotary_embed
        self.dropout = dropout
        self.norm = RMSNorm(dim) if norm is None else norm
        self.to_qk = nn.Linear(dim, 2 * heads * dim_head, bias=False)
        self.to_v = nn.Linear(dim, v_width, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(v_width, dim, bias=False), nn.Dropout(dropout))

    def set_cuda_attention_backend(self, backend=None):
        pass

    def set_mps_attention_backend(self, backend=None, min_tokens=128):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (b, t, band, dim)
        b, t, f, _ = x.shape
        h, dh, dv, s = self.heads, self.dim_head, self.v_dim, self.stride
        xp = block_mean(x, s) if s > 1 else x
        y = self.norm(xp)
        blocks = y.shape[1]
        bt = b * blocks
        q, k = self.to_qk(y).view(bt, f, 2, h, dh).unbind(2)
        if self.rotary_embed is not None:
            q, k = rotate_qk_fast_bnhd(self.rotary_embed, q, k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = self.to_v(y).view(bt, f, h, dv).transpose(1, 2)
        gates = self.to_gates(y.reshape(bt, f, -1)).sigmoid().unsqueeze(-1)
        a = torch.softmax(q @ k.transpose(-1, -2) * (dh ** -0.5), -1)
        if self.training and self.dropout:
            a = F.dropout(a, self.dropout)
        attn = (a @ v).transpose(1, 2)
        out = attn * gates
        out = self.to_out(out.flatten(-2)).view(b, blocks, f, -1)
        return expand_blocks(out, s, t)


def _scaled_patch_ffn_conv_mult(dim: int, base_mult: float) -> float:
    """Sub-linear ``sqrt(dim / 192)`` hidden scaling for TemporalConvBlock above dim=192.

    Preserves exact historical width for ``dim <= 192`` (e.g. ``192 * 1.5 / 2 = 144``)
    and scales smoothly to ``~208`` at ``dim=384`` instead of growing O(dim^2).
    """
    if dim <= 192:
        return base_mult
    return base_mult * ((192.0 / float(dim)) ** 0.5)


def _scaled_patch_ffn_hidden(dim: int, base_ratio: float, *, is_first_layer: bool) -> int:
    """Scale PatchSwiGLU hidden width with ``dim`` while capping L1+ ratio at 2/3 for large dim."""
    if dim <= 192:
        return _patch_ffn_hidden(dim, base_ratio)
    if is_first_layer:
        eff_ratio = max(1.0, base_ratio * ((192.0 / float(dim)) ** 0.25))
    else:
        eff_ratio = max(2.0 / 3.0, base_ratio * ((192.0 / float(dim)) ** 0.585))
    return _patch_ffn_hidden(dim, eff_ratio)


def _scaled_static_v_width(dim: int, heads: int) -> int:
    """Cap StaticBandMixer value width at 192 (aligned to ``heads``) above dim=192."""
    if dim <= 192:
        return dim
    cap = (192 // heads) * heads if heads <= 192 else dim
    return min(dim, max(heads, cap))


def _resolve_patch_ffn_schedule(
    prof: dict[str, object], depth: int
) -> tuple[tuple[int, ...], int, tuple[int, ...], tuple[float, ...]]:
    """Scale a 6-layer ``patch_ffn`` schedule cleanly to arbitrary ``depth >= 2``."""
    base_strides = tuple(prof["ffn_strides"])
    base_ratios = tuple(prof["ffn_ratios"])
    if depth == 6:
        return POOL_KV_ATTENTION_LAYERS, int(prof["static_layers"]), base_strides, base_ratios
    pkv_layers = tuple(sorted({0, *range(4, max(1, depth - 1), 4), max(0, depth - 2)}))
    static_layers = depth // 2
    ffn_strides = tuple(
        base_strides[0] if i == 0 else (base_strides[1] if i < static_layers else base_strides[-1])
        for i in range(depth)
    )
    ffn_ratios = tuple(base_ratios[0] if i == 0 else base_ratios[-1] for i in range(depth))
    return pkv_layers, static_layers, ffn_strides, ffn_ratios


def apply_roformer_variant(
    model: nn.Module,
    variant: str,
    *,
    dim: int,
    heads: int,
    dim_head: int,
    attn_dropout: float,
    ff_dropout: float,
    layer_dims: "tuple[int, ...] | None" = None,
) -> nn.Module:
    """Rewire a freshly constructed ``BSRoformer`` into the requested mechanism variant."""
    canonical = normalize_roformer_variant(variant)
    model.variant = canonical
    if canonical == "baseline":
        model.freq_4d = False
        return model

    depth = len(model.layers)
    num_bands = len(model.band_split.to_features)
    if canonical in PATCH_FFN_PROFILES:
        if depth < 2 or model.skip_connection:
            raise ValueError(
                f"BS-RoFormer variant {canonical!r} requires depth>=2 and skip_connection=False (got depth={depth}, skip_connection={model.skip_connection})"
            )
    elif depth != 6 or model.skip_connection:
        raise ValueError(
            f"BS-RoFormer variant {canonical!r} requires depth=6 and skip_connection=False (got depth={depth}, skip_connection={model.skip_connection})"
        )

    if layer_dims is None:
        dims = (dim,) * depth
    else:
        dims = tuple(int(d) for d in layer_dims)
        if len(dims) != depth:
            raise ValueError(f"layer_dims must have {depth} entries, got {len(dims)}")
        if any(d <= 0 for d in dims):
            raise ValueError(f"layer_dims must be positive, got {dims}")
        if canonical not in PATCH_FFN_PROFILES:
            raise ValueError(
                f"per-layer widths (layer_dims) are only supported for patch_ffn variants, got {canonical!r}"
            )
    model.layer_dims = dims

    spec = _CONV_TIME_SPECS[canonical]
    for layer in model.layers:
        layer[0] = nn.Identity()

    patch_prof = PATCH_FFN_PROFILES.get(canonical, {})
    conv_right_pad = patch_prof.get("conv_right_pad")
    kv_window_tokens = patch_prof.get("kv_window_tokens")
    kv_lookahead_blocks = patch_prof.get("kv_lookahead_blocks")
    conv_k = int(patch_prof.get("conv_k", 31))

    is_patch_ffn = canonical in PATCH_FFN_PROFILES
    conv_mult_dim = _scaled_patch_ffn_conv_mult(dim, float(spec["mult"])) if is_patch_ffn else float(spec["mult"])

    with torch.random.fork_rng(devices=[]):
        conv_template = TemporalConvBlock(
            dim=dim,
            mult=conv_mult_dim,
            dilations=tuple(spec["dilations"]),
            k=conv_k,
            dropout=ff_dropout,
            gate_dropout=bool(spec["gate_dropout"]),
            gate_first=is_patch_ffn,
            right_pad=None if conv_right_pad is None else int(conv_right_pad),
        )
    # Widths are per-layer: ``dims[i]`` is the channel count inside layer i's
    # temporal branch and both frequency sub-blocks. Deep-copying one template
    # keeps every layer identical to the historical all-``dim`` checkpoint, so a
    # uniform shape stays bit-for-bit RNG/state_dict compatible; only the layers
    # that actually change width are rebuilt below.
    model.convs = nn.ModuleList(copy.deepcopy(conv_template) for _ in range(depth))
    model.temporal_norms = nn.ModuleList(RMSNorm(dims[i]) for i in range(depth))
    model.layer_ins = nn.ModuleList([nn.Identity() for _ in range(depth)])
    model.out_up = nn.Identity()
    model.freq_4d = False

    prev_dim = dim
    for i in range(depth):
        if dims[i] != prev_dim:
            model.layer_ins[i] = nn.Sequential(RMSNorm(prev_dim), nn.Linear(prev_dim, dims[i], bias=False))
        if dims[i] != dim:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(6600 + i)
                conv_mult_i = _scaled_patch_ffn_conv_mult(dims[i], float(spec["mult"])) if is_patch_ffn else float(spec["mult"])
                model.convs[i] = TemporalConvBlock(
                    dim=dims[i],
                    mult=conv_mult_i,
                    dilations=tuple(spec["dilations"]),
                    k=conv_k,
                    dropout=ff_dropout,
                    gate_dropout=bool(spec["gate_dropout"]),
                    gate_first=is_patch_ffn,
                    right_pad=None if conv_right_pad is None else int(conv_right_pad),
                )
        prev_dim = dims[i]
    if dims[-1] != dim:
        model.out_up = nn.Sequential(RMSNorm(dims[-1]), nn.Linear(dims[-1], dim, bias=False))

    rotary = model.layers[0][1].layers[0][0].rotary_embed

    pkv_layers = POOL_KV_ATTENTION_LAYERS
    if canonical in PATCH_FFN_PROFILES:
        pkv_layers, static_layers, ffn_strides, ffn_ratios = _resolve_patch_ffn_schedule(
            PATCH_FFN_PROFILES[canonical], depth
        )

    if canonical in ("pool_kv", "static_stride", *PATCH_FFN_PROFILES.keys()):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(6204)
            pkv_heads = min(2, heads)
            for i in pkv_layers:
                model.convs[i] = PooledKVAttention(
                    dims[i],
                    rotary,
                    attn_dropout,
                    head_dim=dim_head,
                    heads=pkv_heads,
                    kv_window_tokens=None if kv_window_tokens is None else int(kv_window_tokens),
                    kv_lookahead_blocks=None if kv_lookahead_blocks is None else int(kv_lookahead_blocks),
                )

    if canonical == "static_stride":
        with torch.random.fork_rng(devices=[]):
            for i, (_, frequency) in enumerate(model.layers):
                attention, feedforward = frequency.layers[0]
                torch.manual_seed(6300 + i)
                if i < STATIC_STRIDE_STATIC_LAYERS:
                    frequency.layers[0][0] = StaticBandMixer(
                        dim, attention.heads, attn_dropout, norm=attention.norm, num_bands=num_bands
                    )
                else:
                    frequency.layers[0][0] = SlowBandAttention(
                        dim,
                        attention.heads,
                        dim_head,
                        STATIC_STRIDE_V_WIDTH,
                        STATIC_STRIDE_FRAME_STRIDE,
                        attn_dropout,
                        attention.rotary_embed,
                        norm=attention.norm,
                    )
                    frequency.layers[0][1] = BlockFeedForward(feedforward, STATIC_STRIDE_FRAME_STRIDE)
        model.freq_4d = True

    elif canonical in PATCH_FFN_PROFILES:
        prof = PATCH_FFN_PROFILES[canonical]
        slow_heads = max(1, int(round(heads * float(prof["slow_head_ratio"]))))
        slow_v_dim = max(1, dim_head // 4)
        slow_v_width = slow_heads * slow_v_dim
        slow_stride = int(prof["slow_stride"])
        with torch.random.fork_rng(devices=[]):
            for i, (_, frequency) in enumerate(model.layers):
                attention, _ = frequency.layers[0]
                torch.manual_seed(6500 + i)
                d_i = dims[i]
                # A narrowed layer cannot reuse the transformer's full-width
                # RMSNorm gamma; the parameter lives at the same state-dict path
                # either way, so full-width layers still share the original.
                norm_i = attention.norm if d_i == dim else None
                if i < static_layers:
                    frequency.layers[0][0] = StaticBandMixer(
                        d_i,
                        attention.heads,
                        attn_dropout,
                        norm=norm_i,
                        num_bands=num_bands,
                        v_width=_scaled_static_v_width(d_i, attention.heads),
                    )
                else:
                    frequency.layers[0][0] = SlowBandAttention(
                        d_i,
                        slow_heads,
                        dim_head,
                        slow_v_width,
                        slow_stride,
                        attn_dropout,
                        attention.rotary_embed,
                        norm=norm_i,
                    )
                frequency.layers[0][1] = PatchSwiGLU(
                    dim=d_i,
                    stride=ffn_strides[i],
                    hidden=_scaled_patch_ffn_hidden(d_i, ffn_ratios[i], is_first_layer=(i == 0)),
                    dropout=ff_dropout,
                )
        model.freq_4d = True

    elif canonical in HOURGLASS_PROFILES:
        prof = HOURGLASS_PROFILES[canonical]
        with torch.random.fork_rng(devices=[]):
            for i, tspec in enumerate(prof["time_cfg"]):
                torch.manual_seed(6400 + i)
                kind = tspec[0]
                if kind == "pkv":
                    _, qs, kvs, r = tspec
                    r_eff = min(r, num_bands)
                    model.convs[i] = StridedPooledKVAttention(
                        dim, rotary, attn_dropout, q_stride=qs, kv_stride=kvs, bands_r=r_eff, num_bands=num_bands, head_dim=dim_head
                    )
                elif kind == "conv":
                    _, s, k, r = tspec
                    r_eff = min(r, num_bands)
                    if s == 1 and k == 31 and r_eff == num_bands:
                        continue
                    model.convs[i] = StridedLatentTemporalConv(
                        dim,
                        stride=s,
                        k=k,
                        bands_r=r_eff,
                        num_bands=num_bands,
                        mult=4,
                        dilations=(1,),
                        dropout=ff_dropout,
                    )
            for i, (_, frequency) in enumerate(model.layers):
                attention, feedforward = frequency.layers[0]
                torch.manual_seed(6450 + i)
                as_ = prof["freq_attn_stride"][i]
                fs_ = prof["freq_ffn_stride"][i]
                if i < STATIC_STRIDE_STATIC_LAYERS:
                    frequency.layers[0][0] = BlockStaticBandMixer(
                        dim, attention.heads, as_, attn_dropout, norm=attention.norm, num_bands=num_bands
                    )
                else:
                    frequency.layers[0][0] = BlockSlowBandAttention(
                        dim,
                        attention.heads,
                        dim_head,
                        int(prof["v_width"]),
                        as_,
                        attn_dropout,
                        attention.rotary_embed,
                        norm=attention.norm,
                    )
                if fs_ > 1:
                    frequency.layers[0][1] = BlockFeedForward(feedforward, fs_)
        model.freq_4d = True

    return model


def forward_roformer_variant_mask_core(model: nn.Module, stft_repr: torch.Tensor) -> torch.Tensor:
    """Shared dual-axis forward core for BSRoformer / MelBandRoformer non-baseline variants."""
    b, fs, t, ri = stft_repr.shape
    features = stft_repr.permute(0, 2, 1, 3).reshape(b, t, fs * ri)
    weights = next(model.band_split.parameters(), None)
    if weights is not None:
        features = features.to(dtype=weights.dtype)
    x = model.band_split(features)
    for i, (_, freq) in enumerate(model.layers):
        x = model.layer_ins[i](x)
        x = model.convs[i](model.temporal_norms[i](x)) + x
        if model.freq_4d:
            x = freq(x)
        else:
            _, _, f, d = x.shape
            x = freq(x.reshape(b * t, f, d)).reshape(b, t, f, d)
    return model._estimate_masks(model.final_norm(model.out_up(x)))
