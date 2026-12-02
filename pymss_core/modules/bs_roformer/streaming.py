"""Stateful ring-cache streaming inference for ``patch_ffn_stream`` and ``patch_ffn_causal``.

Keeps per-chunk activations L3-cache-resident (e.g. ``t_step=64`` frames = 0.74s -> ~3.05 MB fp32)
while preserving exact mathematical parity with full-sequence ``BSRoformer`` / ``MelBandRoformer``
inference via:

- Per-layer sliding-window Ring KV Cache + monotonic RoPE frame offsets for ``PooledKVAttention``
- Per-layer Ring Conv Cache + 4-frame-aligned lookahead buffers for ``TemporalConvBlock``
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from ...device import scatter_add_blocked
from ...vendor_shims import scatter_add_equivalent
from .common import istft_roformer, mask_to_complex_shape, stft_roformer
from .transformer import apply_rotary_emb_fast
from .variants import (
    PooledKVAttention,
    TemporalConvBlock,
    _block_centers,
    _conv_forward_ntc,
    _exact_ceil_pool_t,
)

STREAMING_VARIANTS = frozenset(
    {"patch_ffn_stream", "patch_ffn_stream_s4", "patch_ffn_stream_s4_k15", "patch_ffn_causal"}
)
_BLOCK_ALIGN = 4
_STREAM_KV_MASK_CACHE: dict[tuple[int, int, int, int, int, int, int, str, int | None], torch.Tensor] = {}


def _rotary_cos_sin_positions(
    rotary_embed: nn.Module, positions: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE ``(cos, sin)`` only for ``positions`` — O(chunk) with zero growing cache."""
    freqs_param = rotary_embed.freqs
    if freqs_param.device != positions.device:
        freqs_param = freqs_param.to(device=positions.device)
    angles = positions.to(dtype=freqs_param.dtype)[:, None] * freqs_param[None, :]
    cos = angles.cos().to(dtype=dtype)[None, :, None, :]
    sin = angles.sin().to(dtype=dtype)[None, :, None, :]
    return cos, sin


def _get_streaming_kv_mask(
    emit_t: int,
    k_len: int,
    q_rem: int,
    rel_start: int,
    stride: int,
    kv_win: int,
    la_blk: int,
    device: torch.device,
) -> torch.Tensor:
    key = (emit_t, k_len, q_rem, rel_start, stride, kv_win, la_blk, device.type, device.index)
    mask = _STREAM_KV_MASK_CACHE.get(key)
    if mask is None or mask.device != device:
        bq = ((torch.arange(emit_t, device=device) + q_rem) // stride)[:, None]
        jk = (torch.arange(k_len, device=device) + rel_start)[None, :]
        mask = (jk <= bq + la_blk) & (jk > bq - kv_win)
        if len(_STREAM_KV_MASK_CACHE) > 64:
            _STREAM_KV_MASK_CACHE.clear()
        _STREAM_KV_MASK_CACHE[key] = mask
    return mask


@dataclass
class StreamingState:
    """Mutable per-stream state holding ring KV caches, conv caches, and lookahead FIFOs."""

    kv_caches: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = field(default_factory=dict)
    kv_q_pending: dict[int, torch.Tensor | None] = field(default_factory=dict)
    kv_xn_pending: dict[int, torch.Tensor | None] = field(default_factory=dict)
    kv_q_offset: dict[int, int] = field(default_factory=dict)
    kv_k_offset: dict[int, int] = field(default_factory=dict)
    kv_total_k: dict[int, int] = field(default_factory=dict)
    conv_x_pending: dict[int, torch.Tensor | None] = field(default_factory=dict)
    conv_u_buf: dict[int, torch.Tensor | None] = field(default_factory=dict)


class StreamingRoformer(nn.Module):
    """Ring-cache streaming wrapper for ``patch_ffn_stream`` and ``patch_ffn_causal`` models."""

    def __init__(self, model: nn.Module):
        super().__init__()
        variant = getattr(model, "variant", None)
        if variant not in STREAMING_VARIANTS:
            raise ValueError(
                f"StreamingRoformer requires variant in {sorted(STREAMING_VARIANTS)}, got {variant!r}"
            )
        self.model = model

    def init_state(self) -> StreamingState:
        state = StreamingState()
        for i, mod in enumerate(self.model.convs):
            if isinstance(mod, PooledKVAttention):
                state.kv_caches[i] = None
                state.kv_q_pending[i] = None
                state.kv_xn_pending[i] = None
                state.kv_q_offset[i] = 0
                state.kv_k_offset[i] = 0
                state.kv_total_k[i] = 0
            elif isinstance(mod, TemporalConvBlock):
                state.conv_x_pending[i] = None
                state.conv_u_buf[i] = None
        return state

    def _step_pooled_kv(
        self,
        layer_idx: int,
        mod: PooledKVAttention,
        x_in: torch.Tensor | None,
        state: StreamingState,
        *,
        flush: bool = False,
    ) -> torch.Tensor | None:
        stride = mod.stride
        kv_win = int(mod.kv_window_tokens)
        la_blk = int(mod.kv_lookahead_blocks)
        max_cache = kv_win + la_blk

        if x_in is not None and x_in.shape[1] > 0:
            b, t_new, f_b, d = x_in.shape
            n = b * f_b
            xn_in = self.model.temporal_norms[layer_idx](x_in)
            xf_new = xn_in.transpose(1, 2).reshape(n, t_new, d)
            pooled = _exact_ceil_pool_t(xf_new, stride)
            k_new, v_new = mod.key_value(pooled).unflatten(-1, (2, mod.heads, mod.head_dim)).unbind(-3)
            k_off = state.kv_k_offset[layer_idx]
            centers = k_off + _block_centers(t_new, stride, k_new.device)
            cos_k, sin_k = _rotary_cos_sin_positions(mod.rotary, centers, k_new.dtype)
            k_new = apply_rotary_emb_fast(cos_k, sin_k, k_new).transpose(1, 2)
            v_new = v_new.transpose(1, 2).contiguous()
            state.kv_k_offset[layer_idx] = k_off + t_new
            state.kv_total_k[layer_idx] += pooled.shape[1]

            prev_kv = state.kv_caches[layer_idx]
            if prev_kv is None:
                if k_new.shape[2] > max_cache:
                    k_buf = k_new[:, :, -max_cache:].contiguous()
                    v_buf = v_new[:, :, -max_cache:].contiguous()
                else:
                    k_buf, v_buf = k_new, v_new
            else:
                keep = max_cache - k_new.shape[2]
                if keep <= 0:
                    k_buf = k_new[:, :, -max_cache:].contiguous()
                    v_buf = v_new[:, :, -max_cache:].contiguous()
                else:
                    k_buf = torch.cat((prev_kv[0][:, :, -keep:], k_new), dim=2)
                    v_buf = torch.cat((prev_kv[1][:, :, -keep:], v_new), dim=2)
            state.kv_caches[layer_idx] = (k_buf, v_buf)

        prev_q = state.kv_q_pending[layer_idx]
        prev_xn = state.kv_xn_pending[layer_idx]
        prev_len = 0 if prev_q is None else prev_q.shape[1]
        new_len = 0 if (x_in is None or x_in.shape[1] == 0) else x_in.shape[1]
        total_q = prev_len + new_len
        if total_q == 0:
            return None

        if flush:
            emit_t = total_q
        else:
            # Hold trailing la_blk * stride frames so every emitted frame sees all la_blk future KV tokens.
            avail = total_q - la_blk * stride
            emit_t = (avail // _BLOCK_ALIGN) * _BLOCK_ALIGN if avail > 0 else 0

        if emit_t <= 0:
            if new_len > 0:
                state.kv_q_pending[layer_idx] = x_in if prev_q is None else torch.cat((prev_q, x_in), dim=1)
                state.kv_xn_pending[layer_idx] = xf_new if prev_xn is None else torch.cat((prev_xn, xf_new), dim=1)
            return None

        if emit_t == total_q:
            x_emit = prev_q if new_len == 0 else (x_in if prev_q is None else torch.cat((prev_q, x_in), dim=1))
            xf_emit = prev_xn if new_len == 0 else (xf_new if prev_xn is None else torch.cat((prev_xn, xf_new), dim=1))
            state.kv_q_pending[layer_idx] = None
            state.kv_xn_pending[layer_idx] = None
        elif emit_t >= prev_len:
            take = emit_t - prev_len
            x_emit = x_in[:, :take] if prev_q is None else torch.cat((prev_q, x_in[:, :take]), dim=1)
            xf_emit = (
                xf_new[:, :take].contiguous()
                if prev_xn is None
                else torch.cat((prev_xn, xf_new[:, :take]), dim=1)
            )
            state.kv_q_pending[layer_idx] = x_in[:, take:].contiguous()
            state.kv_xn_pending[layer_idx] = xf_new[:, take:].contiguous()
        else:
            q_pend = prev_q if new_len == 0 else torch.cat((prev_q, x_in), dim=1)
            xn_pend = prev_xn if new_len == 0 else torch.cat((prev_xn, xf_new), dim=1)
            x_emit = q_pend[:, :emit_t]
            xf_emit = xn_pend[:, :emit_t].contiguous()
            state.kv_q_pending[layer_idx] = q_pend[:, emit_t:].contiguous()
            state.kv_xn_pending[layer_idx] = xn_pend[:, emit_t:].contiguous()

        b, _, f_b, d = x_emit.shape
        q = mod.query(xf_emit).unflatten(-1, (mod.heads, mod.head_dim))
        q_off = state.kv_q_offset[layer_idx]
        q_pos = torch.arange(q_off, q_off + emit_t, device=q.device)
        cos_q, sin_q = _rotary_cos_sin_positions(mod.rotary, q_pos, q.dtype)
        q = apply_rotary_emb_fast(cos_q, sin_q, q).transpose(1, 2)
        state.kv_q_offset[layer_idx] = q_off + emit_t

        k_buf, v_buf = state.kv_caches[layer_idx]
        total_k = state.kv_total_k[layer_idx]
        cache_start_blk = total_k - k_buf.shape[2]
        mask = _get_streaming_kv_mask(
            emit_t,
            k_buf.shape[2],
            q_off % stride,
            cache_start_blk - (q_off // stride),
            stride,
            kv_win,
            la_blk,
            q.device,
        )

        out = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=mask)
        gates = mod.gates(xf_emit)
        gates = gates.sigmoid_() if not torch.is_grad_enabled() else gates.sigmoid()
        out = out.transpose(1, 2) * gates.unsqueeze(-1)
        dx = mod.output(out.flatten(-2)).reshape(b, f_b, emit_t, d).transpose(1, 2)
        return x_emit + dx

    def _step_temporal_conv(
        self,
        layer_idx: int,
        mod: TemporalConvBlock,
        x_in: torch.Tensor | None,
        state: StreamingState,
        *,
        flush: bool = False,
    ) -> torch.Tensor | None:
        left_pad = int(mod.left_pad)
        right_pad = int(mod.right_pad)
        k = mod.k
        conv = mod.convs[0]

        u_ntc: torch.Tensor | None = None
        if x_in is not None and x_in.shape[1] > 0:
            b, t_new, f_b, d = x_in.shape
            xn = self.model.temporal_norms[layer_idx](x_in)
            u_raw, v_raw = mod.proj_in(xn).chunk(2, dim=-1)
            if mod.gate_first:
                g = F.silu(u_raw).mul_(v_raw) if not torch.is_grad_enabled() else F.silu(u_raw) * v_raw
            else:
                g = F.silu(v_raw).mul_(u_raw) if not torch.is_grad_enabled() else u_raw * F.silu(v_raw)
            hid = g.shape[-1]
            # Keep conv ring buffer in (N, T, C) so x86 oneDNN channels_last conv2d is zero-copy.
            u_ntc = g.transpose(1, 2).reshape(b * f_b, t_new, hid)
            if state.conv_u_buf[layer_idx] is None and left_pad > 0:
                state.conv_u_buf[layer_idx] = torch.zeros(
                    b * f_b, left_pad, hid, device=u_ntc.device, dtype=u_ntc.dtype
                )

        prev_x = state.conv_x_pending[layer_idx]
        prev_u = state.conv_u_buf[layer_idx]
        prev_x_len = 0 if prev_x is None else prev_x.shape[1]
        new_len = 0 if u_ntc is None else u_ntc.shape[1]
        total_x = prev_x_len + new_len
        if total_x == 0:
            return None

        if flush:
            emit_t = total_x
        else:
            avail = total_x - right_pad
            emit_t = (avail // _BLOCK_ALIGN) * _BLOCK_ALIGN if avail > 0 else 0

        if emit_t <= 0:
            if new_len > 0:
                state.conv_x_pending[layer_idx] = x_in if prev_x is None else torch.cat((prev_x, x_in), dim=1)
                state.conv_u_buf[layer_idx] = u_ntc if prev_u is None else torch.cat((prev_u, u_ntc), dim=1)
            return None

        if flush:
            x_emit = prev_x if new_len == 0 else (x_in if prev_x is None else torch.cat((prev_x, x_in), dim=1))
            u_buf = prev_u if new_len == 0 else (u_ntc if prev_u is None else torch.cat((prev_u, u_ntc), dim=1))
            u_work = F.pad(u_buf, (0, 0, 0, right_pad)) if right_pad > 0 else u_buf
            state.conv_u_buf[layer_idx] = None
            state.conv_x_pending[layer_idx] = None
        else:
            prev_u_len = 0 if prev_u is None else prev_u.shape[1]
            need_len = emit_t + (k - 1)
            if emit_t >= prev_x_len and new_len > 0 and emit_t >= prev_u_len:
                take_x = emit_t - prev_x_len
                x_emit = x_in[:, :take_x] if prev_x is None else torch.cat((prev_x, x_in[:, :take_x]), dim=1)
                rem_x = x_in[:, take_x:]
                state.conv_x_pending[layer_idx] = rem_x.contiguous() if rem_x.shape[1] > 0 else None

                take_u = need_len - prev_u_len
                u_work = (
                    u_ntc[:, :take_u].contiguous()
                    if prev_u is None
                    else torch.cat((prev_u, u_ntc[:, :take_u]), dim=1)
                )
                state.conv_u_buf[layer_idx] = u_ntc[:, emit_t - prev_u_len :].contiguous()
            else:
                x_pend = prev_x if new_len == 0 else (x_in if prev_x is None else torch.cat((prev_x, x_in), dim=1))
                u_buf = prev_u if new_len == 0 else (u_ntc if prev_u is None else torch.cat((prev_u, u_ntc), dim=1))
                x_emit = x_pend[:, :emit_t]
                rem_x = x_pend[:, emit_t:]
                state.conv_x_pending[layer_idx] = rem_x.contiguous() if rem_x.shape[1] > 0 else None
                u_work = u_buf if u_buf.shape[1] == need_len else u_buf[:, :need_len].contiguous()
                state.conv_u_buf[layer_idx] = u_buf[:, emit_t:].contiguous()

        b, _, f_b, d = x_emit.shape
        h_ntc = _conv_forward_ntc(conv, u_work)
        o = F.linear(h_ntc, mod.proj_out.weight, mod.proj_out.bias)
        return x_emit + o.reshape(b, f_b, emit_t, d).transpose(1, 2)

    def _forward_trunk_chunk(
        self,
        feats: torch.Tensor | None,
        state: StreamingState,
        *,
        flush: bool = False,
    ) -> torch.Tensor | None:
        x = None
        if feats is not None and feats.shape[1] > 0:
            w0 = next(self.model.band_split.parameters(), None)
            if w0 is not None and not torch.is_autocast_enabled(feats.device.type) and feats.dtype != w0.dtype:
                feats = feats.to(dtype=w0.dtype)
            x = self.model.band_split(feats)

        for i, (_, freq) in enumerate(self.model.layers):
            mod = self.model.convs[i]
            if x is not None and x.shape[1] > 0:
                x = self.model.layer_ins[i](x)
            if isinstance(mod, PooledKVAttention):
                x = self._step_pooled_kv(i, mod, x, state, flush=flush)
            else:
                x = self._step_temporal_conv(i, mod, x, state, flush=flush)
            if x is not None and x.shape[1] > 0:
                x = freq(x)

        if x is None or x.shape[1] == 0:
            return None
        return self.model.final_norm(self.model.out_up(x))

    def forward_features_chunk(
        self,
        feats: torch.Tensor | None,
        state: StreamingState,
        *,
        flush: bool = False,
    ) -> torch.Tensor | None:
        """Process one ``(B, T_step, F*C*2)`` STFT feature chunk and emit ready masks ``(B, S, T_out, F*C*2)``."""
        x = self._forward_trunk_chunk(feats, state, flush=flush)
        if x is None:
            return None
        return self.model._estimate_masks(x)

    def _apply_masks_to_stft(
        self, stft_repr: torch.Tensor, mask_c: torch.Tensor, context, *, compact_active: bool = False
    ) -> torch.Tensor:
        shared = getattr(self.model, "shared_mask_estimator", None)
        sparse_gate = (
            not compact_active
            and not torch.is_grad_enabled()
            and shared is not None
            and getattr(shared, "presence_threshold", 0.0) > 0.0
        )
        if hasattr(self.model, "freq_indices"):
            stft_complex = torch.view_as_complex(stft_repr.unsqueeze(1))
            num_stems = int(mask_c.shape[1]) if compact_active else self.model._active_source_count()
            b, s, f, t = context.batch, num_stems, stft_complex.shape[2], stft_complex.shape[-1]
            active_idx = None
            if sparse_gate and s > 1:
                active_mask = mask_c.abs().amax(dim=(0, 2, 3, 4)) > 0
                if not bool(active_mask.all()):
                    active_idx = active_mask.nonzero(as_tuple=False).flatten()
                    if active_idx.numel() == 0:
                        return stft_complex.new_zeros((b, s, f, t))
                    mask_c = mask_c.index_select(1, active_idx)
            s_eff = int(mask_c.shape[1])
            if stft_repr.device.type in ("mps", "npu") or scatter_add_blocked(stft_repr.device):
                mask_real = mask_c.contiguous().to(dtype=stft_complex.real.dtype)
                masks_summed = scatter_add_equivalent(mask_real, self.model.freq_indices, 2, f)
                if masks_summed.dtype == torch.bfloat16:
                    masks_summed = masks_summed.float()
                masks_summed = torch.view_as_complex(masks_summed.contiguous())
            else:
                if mask_c.dtype == torch.bfloat16:
                    mask_c = mask_c.float()
                masks_cplx = torch.view_as_complex(mask_c.contiguous()).to(dtype=stft_complex.dtype)
                scatter_indices = self.model.freq_indices[None, None, :, None].expand(b, s_eff, -1, t)
                masks_summed = stft_complex.new_zeros(b, s_eff, f, t)
                masks_summed.scatter_add_(2, scatter_indices, masks_cplx)
            masked_active = stft_complex * (masks_summed / self.model.num_bands_per_channel_freq.clamp(min=1e-8))
            if active_idx is not None:
                full = masked_active.new_zeros((b, s, f, t))
                full.index_copy_(1, active_idx, masked_active)
                return full
            return masked_active
        if mask_c.dtype != stft_repr.dtype:
            mask_c = mask_c.to(dtype=stft_repr.dtype)
        stft_complex = torch.view_as_complex(stft_repr.unsqueeze(1))
        if sparse_gate and mask_c.shape[1] > 1:
            b, s, f, t, _ = mask_c.shape
            active_mask = mask_c.abs().amax(dim=(0, 2, 3, 4)) > 0
            if not bool(active_mask.all()):
                active_idx = active_mask.nonzero(as_tuple=False).flatten()
                if active_idx.numel() == 0:
                    return stft_complex.new_zeros((b, s, f, t))
                mask_act = mask_c.index_select(1, active_idx).contiguous()
                masked_act = stft_complex * torch.view_as_complex(mask_act).to(dtype=stft_complex.dtype)
                full = masked_act.new_zeros((b, s, f, t))
                full.index_copy_(1, active_idx, masked_act)
                return full
        return stft_complex * torch.view_as_complex(mask_c.contiguous()).to(dtype=stft_complex.dtype)

    @torch.inference_mode()
    def separate_streaming(
        self,
        raw_audio: torch.Tensor,
        *,
        t_step: int = 64,
        return_active_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """End-to-end cache-resident streaming separation matching ``model(raw_audio)`` exactly.

        When ``model.shared_mask_estimator`` has ``presence_threshold > 0``, stays compact
        over ONLY the union of active stems across the whole track (skipping zero-fills,
        complex ops, ``scatter_add_``, and ``iSTFT`` for inactive stems). Pass
        ``return_active_only=True`` to return ``(active_audio, active_stem_indices)``
        without allocating silent tracks at all.
        """
        if t_step <= 0 or t_step % _BLOCK_ALIGN != 0:
            raise ValueError(f"t_step must be a positive multiple of {_BLOCK_ALIGN}, got {t_step}")
        stft_repr, context = stft_roformer(self.model, raw_audio)
        band_stft = stft_repr[:, self.model.freq_indices] if hasattr(self.model, "freq_indices") else stft_repr
        self.model._warm_group_cache(band_stft)
        b, fs, total_t, ri = band_stft.shape
        features = band_stft.permute(0, 2, 1, 3).reshape(b, total_t, fs * ri)

        shared = getattr(self.model, "shared_mask_estimator", None)
        use_compact_sparse = (
            shared is not None
            and getattr(shared, "presence_threshold", 0.0) > 0.0
            and self.model._active_source_indices() is None
            and self.model.num_stems > 1
        )
        output_length = context.audio_length if getattr(self.model, "match_input_audio_length", True) else None

        state = self.init_state()
        if not use_compact_sparse:
            mask_chunks: list[torch.Tensor] = []
            for start in range(0, total_t, t_step):
                out_m = self.forward_features_chunk(features[:, start : start + t_step], state, flush=False)
                if out_m is not None:
                    mask_chunks.append(out_m)
            tail_m = self.forward_features_chunk(None, state, flush=True)
            if tail_m is not None:
                mask_chunks.append(tail_m)

            full_mask = torch.cat(mask_chunks, dim=2)
            mask_c = mask_to_complex_shape(full_mask, complex_dim=2)
            masked_spec = self._apply_masks_to_stft(stft_repr, mask_c, context)
            out_wav = istft_roformer(self.model, masked_spec, context, output_length)
            if return_active_only:
                all_idx = torch.arange(self.model._active_source_count(), device=out_wav.device)
                return out_wav, all_idx
            return out_wav

        # Compact sparse path: never allocate (B, S_total, T, F) zero masks for silent stems!
        sparse_chunks: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        for start in range(0, total_t, t_step):
            x_c = self._forward_trunk_chunk(features[:, start : start + t_step], state, flush=False)
            if x_c is not None:
                sparse_chunks.append(shared.forward_active(x_c))
        x_tail = self._forward_trunk_chunk(None, state, flush=True)
        if x_tail is not None:
            sparse_chunks.append(shared.forward_active(x_tail))

        s_total = self.model.num_stems
        any_full = any(idx is None for _, idx in sparse_chunks)
        if any_full:
            union_idx = torch.arange(s_total, device=stft_repr.device, dtype=torch.long)
        else:
            non_empty = [idx for _, idx in sparse_chunks if idx is not None and idx.numel() > 0]
            if not non_empty:
                hop = int(self.model.stft_kwargs.get("hop_length", 512))
                out_len = int(output_length) if output_length is not None else max(1, (total_t - 1) * hop)
                empty_idx = torch.empty(0, device=stft_repr.device, dtype=torch.long)
                if return_active_only:
                    return stft_repr.new_zeros((b, 0, context.channels, out_len)), empty_idx
                return stft_repr.new_zeros((b, s_total, context.channels, out_len))
            union_idx = torch.unique(torch.cat(non_empty), sorted=True)

        u_count = int(union_idx.numel())
        # Fast path when every chunk has the exact same active set (the common case!).
        same_set = (not any_full) and all(
            idx is not None and idx.shape == union_idx.shape and bool(torch.equal(idx, union_idx))
            for _, idx in sparse_chunks
        )
        if same_set or (any_full and all(idx is None for _, idx in sparse_chunks)):
            compact_mask = torch.cat([m for m, _ in sparse_chunks], dim=2)
        else:
            dtype_m = sparse_chunks[0][0].dtype
            d_out = sparse_chunks[0][0].shape[-1]
            compact_mask = torch.zeros((b, u_count, total_t, d_out), device=stft_repr.device, dtype=dtype_m)
            inv_map = torch.full((s_total,), -1, device=stft_repr.device, dtype=torch.long)
            inv_map[union_idx] = torch.arange(u_count, device=stft_repr.device, dtype=torch.long)
            t_cur = 0
            for m_c, idx_c in sparse_chunks:
                tc = m_c.shape[2]
                if idx_c is None:
                    compact_mask[:, :, t_cur : t_cur + tc] = m_c
                elif idx_c.numel() > 0:
                    local_pos = inv_map[idx_c]
                    compact_mask[:, :, t_cur : t_cur + tc].index_copy_(1, local_pos, m_c)
                t_cur += tc

        mask_c = mask_to_complex_shape(compact_mask, complex_dim=2)
        masked_spec = self._apply_masks_to_stft(stft_repr, mask_c, context, compact_active=True)
        # Temporarily bypass redundant active-stem rescan inside istft_roformer (already compact).
        prev_thr = shared.presence_threshold
        shared.presence_threshold = 0.0
        try:
            active_wav = istft_roformer(self.model, masked_spec, context, output_length)
        finally:
            shared.presence_threshold = prev_thr
        if active_wav.ndim == 3:
            active_wav = active_wav.unsqueeze(1)
        if return_active_only:
            return active_wav, union_idx
        if u_count == s_total:
            return active_wav
        full_wav = active_wav.new_zeros((b, s_total, context.channels, active_wav.shape[-1]))
        full_wav.index_copy_(1, union_idx, active_wav)
        return full_wav
