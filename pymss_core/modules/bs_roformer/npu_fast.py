"""Ascend NPU fast training primitives for BS-RoFormer and Mel-Band-RoFormer.

All wrappers preserve exact algebraic parity with stock ``pymss-core`` modules
and convert cleanly back to standard ``state_dict`` keys via
:func:`export_standard_state_dict`, so checkpoints trained with NPU acceleration
load strictly on CPU, CUDA, MPS, MLX, and NPU without any extra flags.
"""

from __future__ import annotations

import math
import os
import types

import torch
import torch.nn.functional as F
from torch import nn

from .bands import BandSplit, MaskEstimator


_OLA_IDX_CACHE: dict[tuple[int, int, int, str, int | None], torch.Tensor] = {}
_DFT_MAT_CACHE: dict[tuple[int, int, str, int | None, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ENV_CACHE: dict[tuple[int, int, int, int, str, int | None], torch.Tensor] = {}


def _get_ola_idx(n_fft: int, hop: int, frames: int, device: torch.device) -> torch.Tensor:
    key = (n_fft, hop, frames, device.type, device.index)
    idx = _OLA_IDX_CACHE.get(key)
    if idx is None or idx.device != device:
        idx = (
            torch.arange(frames, device=device)[:, None] * hop
            + torch.arange(n_fft, device=device)[None, :]
        ).reshape(-1)
        if len(_OLA_IDX_CACHE) > 32:
            _OLA_IDX_CACHE.clear()
        _OLA_IDX_CACHE[key] = idx
    return idx


def _get_dft_mats(
    n_fft: int,
    hop: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (n_fft, hop, device.type, device.index, dtype)
    hit = _DFT_MAT_CACHE.get(key)
    if hit is None or hit[0].device != device:
        w = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
        k = torch.arange(n_fft // 2 + 1, dtype=torch.float32)[:, None]
        n = torch.arange(n_fft, dtype=torch.float32)[None, :]
        ang = 2.0 * math.pi * k * n / n_fft
        fwd_re = torch.cos(ang) * w[None, :]
        fwd_im = -torch.sin(ang) * w[None, :]
        fwd_mat = torch.stack((fwd_re, fwd_im), dim=1).reshape(-1, n_fft).to(device=device, dtype=dtype).contiguous()
        scale = torch.full((n_fft // 2 + 1, 1), 2.0 / n_fft, dtype=torch.float32)
        scale[0] = 1.0 / n_fft
        scale[-1] = 1.0 / n_fft
        inv_re = torch.cos(ang) * scale * w[None, :]
        inv_im = -torch.sin(ang) * scale * w[None, :]
        inv_mat = torch.stack((inv_re, inv_im), dim=1).reshape(-1, n_fft).to(device=device, dtype=dtype).contiguous()
        win2 = (w * w).to(device=device, dtype=torch.float32)
        if len(_DFT_MAT_CACHE) > 24:
            _DFT_MAT_CACHE.clear()
        hit = (fwd_mat, inv_mat, win2)
        _DFT_MAT_CACHE[key] = hit
    return hit


def _get_env(
    n_fft: int,
    hop: int,
    frames: int,
    length: int,
    device: torch.device,
    win2: torch.Tensor,
) -> torch.Tensor:
    key = (n_fft, hop, frames, length, device.type, device.index)
    env = _ENV_CACHE.get(key)
    if env is None or env.device != device:
        pad = n_fft // 2
        idx = _get_ola_idx(n_fft, hop, frames, device)
        env_full = torch.zeros(length + 2 * pad, device=device, dtype=torch.float32)
        env_full.index_add_(0, idx, win2.unsqueeze(0).expand(frames, -1).reshape(-1))
        env = env_full[pad : pad + length].clamp(min=1e-11).contiguous()
        if len(_ENV_CACHE) > 32:
            _ENV_CACHE.clear()
        _ENV_CACHE[key] = env
    return env


class FastGemmSTFT(torch.autograd.Function):
    """Centered Hann-windowed STFT via Cube-Core GEMM with exact reflect-pad adjoint backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, fwd_mat: torch.Tensor, n_fft: int, hop: int):
        pad = n_fft // 2
        xp = F.pad(x.float(), (pad, pad), mode="reflect")
        frames = xp.unfold(-1, n_fft, hop).contiguous()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            out = F.linear(frames.to(fwd_mat.dtype), fwd_mat).float()
        ctx.save_for_backward(fwd_mat)
        ctx.meta = (n_fft, hop, x.shape[-1], frames.shape[1])
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (fwd_mat,) = ctx.saved_tensors
        n_fft, hop, length, frames = ctx.meta
        pad = n_fft // 2
        with torch.amp.autocast(device_type=grad_out.device.type, enabled=False):
            if fwd_mat.dtype == torch.float16:
                g_fp32 = grad_out.float()
                scale = g_fp32.abs().amax().clamp(min=1e-30)
                dframes = torch.matmul((g_fp32 / scale).to(fwd_mat.dtype), fwd_mat).float() * scale
            else:
                dframes = torch.matmul(grad_out.to(fwd_mat.dtype), fwd_mat).float()
        batch = dframes.shape[0]
        idx = _get_ola_idx(n_fft, hop, frames, dframes.device)
        out_pad = torch.zeros(batch, length + 2 * pad, device=dframes.device, dtype=torch.float32)
        out_pad.index_add_(1, idx, dframes.reshape(batch, -1))
        dx = out_pad[:, pad : pad + length].clone()
        dx[:, 1 : pad + 1] += out_pad[:, :pad].flip(1)
        dx[:, length - pad - 1 : length - 1] += out_pad[:, pad + length :].flip(1)
        return dx, None, None, None


class FastGemmISTFT(torch.autograd.Function):
    """Centered Hann-windowed iSTFT via Cube-Core GEMM with exact OLA adjoint backward."""

    @staticmethod
    def forward(
        ctx,
        spec_nt2f: torch.Tensor,
        inv_mat: torch.Tensor,
        env_vec: torch.Tensor,
        n_fft: int,
        hop: int,
        length: int,
    ):
        with torch.amp.autocast(device_type=spec_nt2f.device.type, enabled=False):
            frames = torch.matmul(spec_nt2f.to(inv_mat.dtype), inv_mat).float()
        batch, num_frames, _ = frames.shape
        pad = n_fft // 2
        idx = _get_ola_idx(n_fft, hop, num_frames, frames.device)
        out_pad = torch.zeros(batch, length + 2 * pad, device=frames.device, dtype=torch.float32)
        out_pad.index_add_(1, idx, frames.reshape(batch, -1))
        out = out_pad[:, pad : pad + length] / env_vec
        ctx.save_for_backward(inv_mat, env_vec)
        ctx.meta = (n_fft, hop, length, num_frames)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        inv_mat, env_vec = ctx.saved_tensors
        n_fft, hop, length, _ = ctx.meta
        pad = n_fft // 2
        g_norm = F.pad(grad_out.float() / env_vec, (pad, pad))
        g_frames = g_norm.unfold(-1, n_fft, hop).contiguous()
        with torch.amp.autocast(device_type=grad_out.device.type, enabled=False):
            if inv_mat.dtype == torch.float16:
                scale = g_frames.abs().amax().clamp(min=1e-30)
                dspec = (F.linear((g_frames / scale).to(inv_mat.dtype), inv_mat).float() * scale).to(grad_out.dtype)
            else:
                dspec = F.linear(g_frames.to(inv_mat.dtype), inv_mat).to(grad_out.dtype)
        return dspec, None, None, None, None, None


def fast_multistft_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    fft_sizes: tuple[int, ...] = (512, 1024, 2048),
    dft_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Waveform L1 + multi-resolution complex-STFT L1 loss accelerated by Cube-Core GEMM-DFT."""
    loss = F.l1_loss(pred.float(), target.float())
    batch, channels, length = pred.shape
    p = pred.reshape(batch * channels, length)
    g = target.reshape(batch * channels, length)
    for n_fft in fft_sizes:
        hop = n_fft // 4
        fwd_mat, _, _ = _get_dft_mats(n_fft, hop, pred.device, dft_dtype)
        sp = FastGemmSTFT.apply(p, fwd_mat, n_fft, hop)
        with torch.no_grad():
            sg = FastGemmSTFT.apply(g, fwd_mat, n_fft, hop)
        loss = loss + F.l1_loss(sp.float(), sg.float())
    return loss


class BatchedBandSplit(nn.Module):
    """Native contiguous batched-parameter equivalent of :class:`BandSplit`."""

    def __init__(self, orig: BandSplit):
        super().__init__()
        self.dim_inputs = tuple(orig.dim_inputs)
        self._dim_offsets = tuple(orig._dim_offsets)
        self._dim_groups = tuple(orig._dim_groups)
        self.gammas = nn.ParameterList()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for idx, (start, end, dim_in) in enumerate(self._dim_groups):
            norms = [orig.to_features[i][0] for i in range(start, end)]
            linears = [orig.to_features[i][1] for i in range(start, end)]
            self.gammas.append(nn.Parameter(torch.stack([n.gamma.detach().clone() for n in norms], dim=0).contiguous()))
            self.weights.append(
                nn.Parameter(torch.stack([l.weight.detach().clone().t() for l in linears], dim=0).contiguous())
            )
            self.biases.append(
                nn.Parameter(torch.stack([l.bias.detach().clone() for l in linears], dim=0).contiguous())
            )
            self.register_buffer(f"ones_{idx}", torch.ones(dim_in, device=norms[0].gamma.device, dtype=norms[0].gamma.dtype))

    def warm_group_cache(self, device, dtype):
        return None

    def clear_runtime_cache(self):
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        n_tok = math.prod(lead)
        use_npu = x.device.type == "npu"
        outs = []
        for idx, (start, end, dim_in) in enumerate(self._dim_groups):
            group = end - start
            gx = x[..., self._dim_offsets[start] : self._dim_offsets[end]].reshape(n_tok, group, dim_in)
            ones = getattr(self, f"ones_{idx}")
            if ones.dtype != gx.dtype:
                ones = ones.to(dtype=gx.dtype)
            if use_npu:
                import torch_npu
                gx = torch_npu.npu_rms_norm(gx, ones, epsilon=1e-12)[0]
            else:
                gx = F.rms_norm(gx, (dim_in,), ones, eps=1e-12)
            gamma = self.gammas[idx]
            weight = self.weights[idx]
            bias = self.biases[idx]
            if gamma.dtype != gx.dtype:
                gamma = gamma.to(dtype=gx.dtype)
                weight = weight.to(dtype=gx.dtype)
                bias = bias.to(dtype=gx.dtype)
            gx = gx * gamma
            out = torch.baddbmm(bias.unsqueeze(1), gx.transpose(0, 1), weight).transpose(0, 1)
            outs.append(out)
        return torch.cat(outs, dim=1).reshape(*lead, len(self.dim_inputs), -1)

    def to_standard_state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for idx, (start, end, _) in enumerate(self._dim_groups):
            gammas = self.gammas[idx].detach()
            weights = self.weights[idx].detach()
            biases = self.biases[idx].detach()
            for offset, band_idx in enumerate(range(start, end)):
                out[f"{prefix}to_features.{band_idx}.0.gamma"] = gammas[offset].clone().contiguous()
                out[f"{prefix}to_features.{band_idx}.1.weight"] = weights[offset].t().clone().contiguous()
                out[f"{prefix}to_features.{band_idx}.1.bias"] = biases[offset].clone().contiguous()
        return out


class BatchedMaskEstimator(nn.Module):
    """Native contiguous batched-parameter equivalent of 2-layer :class:`MaskEstimator`."""

    @staticmethod
    def is_compatible(orig: MaskEstimator) -> bool:
        if not isinstance(orig, MaskEstimator) or not orig.to_freqs:
            return False
        for seq in orig.to_freqs:
            if len(seq) != 2 or not isinstance(seq[1], nn.GLU):
                return False
            mlp = seq[0]
            if len(mlp) != 3 or not isinstance(mlp[0], nn.Linear) or not isinstance(mlp[1], nn.Tanh) or not isinstance(mlp[2], nn.Linear):
                return False
        h0 = orig.to_freqs[0][0][0].out_features
        return all(seq[0][0].out_features == h0 for seq in orig.to_freqs)

    def __init__(self, orig: MaskEstimator):
        super().__init__()
        self.dim_inputs = tuple(orig.dim_inputs)
        self._dim_groups = tuple(orig._dim_groups)
        self._group_sizes = tuple(end - start for start, end, _ in self._dim_groups)
        lins1 = [orig.to_freqs[i][0][0] for i in range(len(self.dim_inputs))]
        self.w1 = nn.Parameter(torch.stack([l.weight.detach().clone().t() for l in lins1], dim=0).contiguous())
        self.b1 = nn.Parameter(torch.stack([l.bias.detach().clone() for l in lins1], dim=0).contiguous())
        self.w2 = nn.ParameterList()
        self.b2 = nn.ParameterList()
        for start, end, _ in self._dim_groups:
            lins2 = [orig.to_freqs[i][0][2] for i in range(start, end)]
            self.w2.append(nn.Parameter(torch.stack([l.weight.detach().clone().t() for l in lins2], dim=0).contiguous()))
            self.b2.append(nn.Parameter(torch.stack([l.bias.detach().clone() for l in lins2], dim=0).contiguous()))

    def clear_runtime_cache(self):
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, bands, dim = x.shape
        xf = x.reshape(batch * frames, bands, dim).transpose(0, 1)
        w1 = self.w1 if self.w1.dtype == xf.dtype else self.w1.to(dtype=xf.dtype)
        b1 = self.b1 if self.b1.dtype == xf.dtype else self.b1.to(dtype=xf.dtype)
        hidden = torch.tanh(torch.baddbmm(b1.unsqueeze(1), xf, w1))
        outs = []
        for idx, (hg, (start, end, dim_in)) in enumerate(zip(hidden.split(self._group_sizes, dim=0), self._dim_groups)):
            w2 = self.w2[idx]
            b2 = self.b2[idx]
            if w2.dtype != hg.dtype:
                w2 = w2.to(dtype=hg.dtype)
                b2 = b2.to(dtype=hg.dtype)
            out = F.glu(torch.baddbmm(b2.unsqueeze(1), hg, w2), dim=-1)
            outs.append(out.transpose(0, 1).reshape(batch, frames, (end - start) * dim_in))
        return torch.cat(outs, dim=-1)

    def to_standard_state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        w1 = self.w1.detach()
        b1 = self.b1.detach()
        for idx, (start, end, _) in enumerate(self._dim_groups):
            w2 = self.w2[idx].detach()
            b2 = self.b2[idx].detach()
            for offset, band_idx in enumerate(range(start, end)):
                out[f"{prefix}to_freqs.{band_idx}.0.0.weight"] = w1[band_idx].t().clone().contiguous()
                out[f"{prefix}to_freqs.{band_idx}.0.0.bias"] = b1[band_idx].clone().contiguous()
                out[f"{prefix}to_freqs.{band_idx}.0.2.weight"] = w2[offset].t().clone().contiguous()
                out[f"{prefix}to_freqs.{band_idx}.0.2.bias"] = b2[offset].clone().contiguous()
        return out


def _make_fast_bsr_forward(dft_dtype: torch.dtype):
    def _fast_forward(self, raw_audio: torch.Tensor) -> torch.Tensor:
        if raw_audio.ndim == 2:
            raw_audio = raw_audio.unsqueeze(1)
        batch, channels, length = raw_audio.shape
        n_fft = int(self.stft_kwargs["n_fft"])
        hop = int(self.stft_kwargs["hop_length"])
        freq_bins = n_fft // 2 + 1
        fwd_mat, inv_mat, win2 = _get_dft_mats(n_fft, hop, raw_audio.device, dft_dtype)
        with torch.no_grad():
            spec = FastGemmSTFT.apply(raw_audio.reshape(batch * channels, length), fwd_mat, n_fft, hop)
        frames = spec.shape[1]
        spec_5d = spec.reshape(batch, channels, frames, freq_bins, 2)
        feats = spec_5d.permute(0, 2, 3, 1, 4).reshape(batch, frames, freq_bins * channels * 2)
        w0 = next(self.band_split.parameters(), None)
        if w0 is not None and not torch.is_autocast_enabled(raw_audio.device.type) and feats.dtype != w0.dtype:
            feats = feats.to(dtype=w0.dtype)
        x = self.band_split(feats)
        for i, (_, freq) in enumerate(self.layers):
            x = self.layer_ins[i](x)
            x = self.convs[i](self.temporal_norms[i](x)) + x
            x = freq(x)
        masks = self._estimate_masks(self.final_norm(self.out_up(x)))  # (B, S, T, F*C*2)
        s_out = masks.shape[1]
        masks_6d = masks.float().reshape(batch, s_out, frames, freq_bins, channels, 2).permute(0, 1, 4, 2, 3, 5)
        sr = spec_5d[:, None, ..., 0].float()
        si = spec_5d[:, None, ..., 1].float()
        mr, mi = masks_6d[..., 0], masks_6d[..., 1]
        masked = torch.stack((sr * mr - si * mi, sr * mi + si * mr), dim=-1).reshape(
            batch * s_out * channels, frames, freq_bins * 2
        )
        env = _get_env(n_fft, hop, frames, length, raw_audio.device, win2)
        wav = FastGemmISTFT.apply(masked, inv_mat, env, n_fft, hop, length)
        wav = wav.reshape(batch, s_out, channels, length)
        return wav[:, 0] if s_out == 1 else wav

    return _fast_forward


def enable_npu_fast_training(
    model: nn.Module,
    *,
    batch_bands: bool = True,
    fast_stft: bool = True,
    dft_dtype: torch.dtype = torch.float16,
    enable_npu_rope: bool = True,
) -> nn.Module:
    """Apply Ascend NPU training accelerations in-place while preserving checkpoint exportability."""
    if enable_npu_rope:
        os.environ["PYMSS_NPU_ROPE"] = "1"
    if hasattr(torch, "npu"):
        try:
            torch.npu.matmul.allow_hf32 = True
        except Exception:
            pass
    if batch_bands and isinstance(getattr(model, "band_split", None), BandSplit):
        model.band_split = BatchedBandSplit(model.band_split)
    if batch_bands and hasattr(model, "mask_estimators"):
        for idx, est in enumerate(model.mask_estimators):
            if BatchedMaskEstimator.is_compatible(est):
                model.mask_estimators[idx] = BatchedMaskEstimator(est)
    if (
        fast_stft
        and type(model).__name__ == "BSRoformer"
        and getattr(model, "variant", "baseline") != "baseline"
        and getattr(model, "freq_4d", False)
        and not getattr(model, "zero_dc", False)
        and not getattr(model, "skip_connection", False)
        and (
            getattr(model, "shared_mask_estimator", None) is not None
            or len(getattr(model, "mask_estimators", ())) >= 1
        )
        and not model.stft_kwargs.get("normalized", False)
        and int(model.stft_kwargs.get("n_fft", 0)) == int(model.stft_kwargs.get("win_length", -1))
    ):
        model._orig_forward_before_npu_fast = model.forward
        model.forward = types.MethodType(_make_fast_bsr_forward(dft_dtype), model)
    return model


def export_standard_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a standard ``BSRoformer`` / ``MelBandRoformer`` state_dict even if batched band modules are active."""
    raw = model.state_dict()
    out: dict[str, torch.Tensor] = {}
    skip_prefixes: list[str] = []
    if isinstance(getattr(model, "band_split", None), BatchedBandSplit):
        skip_prefixes.append("band_split.")
        out.update(model.band_split.to_standard_state_dict(prefix="band_split."))
    if hasattr(model, "mask_estimators"):
        for idx, est in enumerate(model.mask_estimators):
            if isinstance(est, BatchedMaskEstimator):
                prefix = f"mask_estimators.{idx}."
                skip_prefixes.append(prefix)
                out.update(est.to_standard_state_dict(prefix=prefix))
    for k, v in raw.items():
        if any(k.startswith(p) for p in skip_prefixes):
            continue
        out[k] = v.detach().clone()
    return out
