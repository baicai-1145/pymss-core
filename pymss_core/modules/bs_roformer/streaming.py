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

from .common import istft_roformer, mask_to_complex_shape, stft_roformer
from .transformer import apply_rotary_emb_fast, cached_rotary_cos_sin
from .variants import (
    PooledKVAttention,
    TemporalConvBlock,
    _block_centers,
    _conv_forward,
    _exact_ceil_pool_t,
)

STREAMING_VARIANTS = frozenset({"patch_ffn_stream", "patch_ffn_causal"})
_BLOCK_ALIGN = 4


@dataclass
class StreamingState:
    """Mutable per-stream state holding ring KV caches, conv caches, and lookahead FIFOs."""

    kv_caches: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = field(default_factory=dict)
    kv_q_pending: dict[int, torch.Tensor | None] = field(default_factory=dict)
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
            cos, sin = cached_rotary_cos_sin(mod.rotary, k_off + t_new, k_new.device, k_new.dtype)
            centers = k_off + _block_centers(t_new, stride, k_new.device)
            k_new = apply_rotary_emb_fast(cos.index_select(1, centers), sin.index_select(1, centers), k_new).transpose(1, 2)
            v_new = v_new.transpose(1, 2).contiguous()
            state.kv_k_offset[layer_idx] = k_off + t_new
            state.kv_total_k[layer_idx] += pooled.shape[1]

            prev_kv = state.kv_caches[layer_idx]
            if prev_kv is None:
                k_buf, v_buf = k_new, v_new
            else:
                k_buf = torch.cat((prev_kv[0], k_new), dim=2)[:, :, -max_cache:].contiguous()
                v_buf = torch.cat((prev_kv[1], v_new), dim=2)[:, :, -max_cache:].contiguous()
            state.kv_caches[layer_idx] = (k_buf, v_buf)

            prev_q = state.kv_q_pending[layer_idx]
            state.kv_q_pending[layer_idx] = x_in if prev_q is None else torch.cat((prev_q, x_in), dim=1)

        q_pend = state.kv_q_pending[layer_idx]
        if q_pend is None or q_pend.shape[1] == 0:
            return None

        if flush:
            emit_t = q_pend.shape[1]
        else:
            # Hold trailing la_blk * stride frames so every emitted frame sees all la_blk future KV tokens.
            avail = q_pend.shape[1] - la_blk * stride
            emit_t = (avail // _BLOCK_ALIGN) * _BLOCK_ALIGN if avail > 0 else 0

        if emit_t <= 0:
            return None

        x_emit = q_pend[:, :emit_t]
        rem = q_pend[:, emit_t:]
        state.kv_q_pending[layer_idx] = rem if rem.shape[1] > 0 else None

        b, _, f_b, d = x_emit.shape
        n = b * f_b
        xn_emit = self.model.temporal_norms[layer_idx](x_emit)
        xf_emit = xn_emit.transpose(1, 2).reshape(n, emit_t, d)
        q = mod.query(xf_emit).unflatten(-1, (mod.heads, mod.head_dim))
        q_off = state.kv_q_offset[layer_idx]
        cos, sin = cached_rotary_cos_sin(mod.rotary, q_off + emit_t, q.device, q.dtype)
        q = apply_rotary_emb_fast(cos[:, q_off : q_off + emit_t], sin[:, q_off : q_off + emit_t], q).transpose(1, 2)
        state.kv_q_offset[layer_idx] = q_off + emit_t

        k_buf, v_buf = state.kv_caches[layer_idx]
        total_k = state.kv_total_k[layer_idx]
        cache_start_blk = total_k - k_buf.shape[2]
        bq = ((torch.arange(emit_t, device=q.device) + q_off) // stride)[:, None]
        jk = (torch.arange(k_buf.shape[2], device=q.device) + cache_start_blk)[None, :]
        mask = (jk <= bq + la_blk) & (jk > bq - kv_win)

        out = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=mask)
        out = out.transpose(1, 2) * mod.gates(xf_emit).sigmoid().unsqueeze(-1)
        dx = mod.output(out.flatten(-2)).reshape(b, f_b, emit_t, d).transpose(1, 2).contiguous()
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

        if x_in is not None and x_in.shape[1] > 0:
            b, t_new, f_b, d = x_in.shape
            xn = self.model.temporal_norms[layer_idx](x_in)
            u_raw, v_raw = mod.proj_in(xn).chunk(2, dim=-1)
            g = F.silu(u_raw) * v_raw if mod.gate_first else u_raw * F.silu(v_raw)
            hid = g.shape[-1]
            u_nct = g.permute(0, 2, 1, 3).reshape(b * f_b, t_new, hid).transpose(1, 2).contiguous()

            prev_u = state.conv_u_buf[layer_idx]
            if prev_u is None:
                zeros = torch.zeros(b * f_b, hid, left_pad, device=u_nct.device, dtype=u_nct.dtype)
                state.conv_u_buf[layer_idx] = torch.cat((zeros, u_nct), dim=-1)
            else:
                state.conv_u_buf[layer_idx] = torch.cat((prev_u, u_nct), dim=-1)

            prev_x = state.conv_x_pending[layer_idx]
            state.conv_x_pending[layer_idx] = x_in if prev_x is None else torch.cat((prev_x, x_in), dim=1)

        x_pend = state.conv_x_pending[layer_idx]
        if x_pend is None or x_pend.shape[1] == 0:
            return None

        u_buf = state.conv_u_buf[layer_idx]
        if flush:
            if right_pad > 0:
                u_work = F.pad(u_buf, (0, right_pad))
            else:
                u_work = u_buf
            emit_t = x_pend.shape[1]
            state.conv_u_buf[layer_idx] = None
            state.conv_x_pending[layer_idx] = None
        else:
            avail = x_pend.shape[1] - right_pad
            emit_t = (avail // _BLOCK_ALIGN) * _BLOCK_ALIGN if avail > 0 else 0
            if emit_t <= 0:
                return None
            u_work = u_buf[:, :, : emit_t + (k - 1)]
            state.conv_u_buf[layer_idx] = u_buf[:, :, emit_t:].contiguous()
            rem = x_pend[:, emit_t:]
            state.conv_x_pending[layer_idx] = rem if rem.shape[1] > 0 else None

        x_emit = x_pend[:, :emit_t]
        b, _, f_b, d = x_emit.shape
        h = _conv_forward(conv, u_work)
        o = torch.matmul(mod.proj_out.weight, h) + mod.proj_out.bias[:, None]
        dx = o.reshape(b, f_b, d, emit_t).permute(0, 3, 1, 2).contiguous()
        return x_emit + dx

    def forward_features_chunk(
        self,
        feats: torch.Tensor | None,
        state: StreamingState,
        *,
        flush: bool = False,
    ) -> torch.Tensor | None:
        """Process one ``(B, T_step, F*C*2)`` STFT feature chunk and emit ready masks ``(B, S, T_out, F*C*2)``."""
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
        return self.model._estimate_masks(self.model.final_norm(self.model.out_up(x)))

    @torch.inference_mode()
    def separate_streaming(self, raw_audio: torch.Tensor, *, t_step: int = 64) -> torch.Tensor:
        """End-to-end cache-resident streaming separation matching ``model(raw_audio)`` exactly."""
        if t_step <= 0 or t_step % _BLOCK_ALIGN != 0:
            raise ValueError(f"t_step must be a positive multiple of {_BLOCK_ALIGN}, got {t_step}")
        stft_repr, context = stft_roformer(self.model, raw_audio)
        self.model._warm_group_cache(stft_repr)
        b, fs, total_t, ri = stft_repr.shape
        features = stft_repr.permute(0, 2, 1, 3).reshape(b, total_t, fs * ri)

        state = self.init_state()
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
        if mask_c.dtype != stft_repr.dtype:
            mask_c = mask_c.to(dtype=stft_repr.dtype)
        masked_spec = torch.view_as_complex(stft_repr.unsqueeze(1)) * torch.view_as_complex(mask_c).to(dtype=torch.complex64)
        return istft_roformer(self.model, masked_spec, context, context.audio_length)
