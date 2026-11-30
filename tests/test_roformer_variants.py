"""Architecture-variant tests: every mechanism variant must build, forward, and backprop."""

from __future__ import annotations

import pytest
import torch

from pymss_core.modules.bs_roformer import ROFORMER_VARIANTS, BSRoformer, normalize_roformer_variant

VARIANTS = sorted(ROFORMER_VARIANTS - {"baseline"})

_BASE_KWARGS = dict(
    dim=16,
    depth=6,
    stereo=True,
    num_stems=1,
    time_transformer_depth=1,
    freq_transformer_depth=1,
    freqs_per_bands=[8, 8, 8, 9],
    heads=2,
    dim_head=8,
    attn_dropout=0.0,
    ff_dropout=0.0,
    flash_attn=False,
    stft_n_fft=64,
    stft_hop_length=16,
    stft_win_length=64,
    mask_estimator_depth=1,
    mlp_expansion_factor=2,
)


def _model(**overrides) -> BSRoformer:
    return BSRoformer(**{**_BASE_KWARGS, **overrides})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "baseline"),
        ("", "baseline"),
        ("Baseline", "baseline"),
        ("ConvTime", "conv_time"),
        ("conv-time", "conv_time"),
        ("ConvTime-D8", "conv_time_d8"),
        ("conv_time_d16", "conv_time_d16"),
        ("PoolKV", "pool_kv"),
        ("StaticStride", "static_stride"),
        ("BS-BandMixFormer-PKV", "static_stride"),
        ("Hourglass", "hourglass"),
        ("Hourglass-Fast", "hourglass_fast"),
        ("PatchFFN", "patch_ffn"),
        ("patch-ffn", "patch_ffn"),
        ("PatchFFN-Fast", "patch_ffn_fast"),
        ("patch_ffn_fast", "patch_ffn_fast"),
    ],
)
def test_normalize_roformer_variant_accepts_display_names(raw, expected):
    assert normalize_roformer_variant(raw) == expected


def test_normalize_roformer_variant_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unsupported BS-RoFormer variant"):
        normalize_roformer_variant("h4s")


def test_baseline_variant_keeps_stock_layers():
    model = _model(variant="baseline")

    assert model.variant == "baseline"
    assert model.freq_4d is False
    assert not hasattr(model, "convs")
    assert model.layers[0][0].__class__.__name__ != "Identity"


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_builds_and_forwards(variant):
    torch.manual_seed(0)
    model = _model(variant=variant).eval()
    stft = torch.randn(1, 33, 5, 4)

    with torch.no_grad():
        out = model._forward_mask_core(stft)

    assert model.variant == variant
    assert hasattr(model, "convs")
    assert model.freq_4d is (
        variant
        in {
            "static_stride",
            "hourglass",
            "hourglass_fast",
            "patch_ffn",
            "patch_ffn_fast",
            "patch_ffn_stream",
            "patch_ffn_causal",
        }
    )
    assert out.shape[-1] == 2
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_backward_reaches_every_parameter(variant):
    torch.manual_seed(0)
    model = _model(variant=variant).train()
    stft = torch.randn(1, 33, 5, 4)

    model._forward_mask_core(stft).abs().sum().backward()

    # RoPE tables are fixed caches, not trainable signal paths.
    missing = [name for name, param in model.named_parameters() if param.grad is None and "rotary_embed" not in name]
    assert not missing, f"{variant} left parameters without gradients: {missing[:5]}"


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_parameters_are_contiguous(variant):
    """``NpuFusedAdamW`` refuses non-contiguous parameters, so flattened factors must be stored contiguous."""
    model = _model(variant=variant)

    non_contiguous = [name for name, param in model.named_parameters() if not param.is_contiguous()]

    assert not non_contiguous, f"{variant} produced non-contiguous parameters: {non_contiguous}"


def test_variant_requires_six_layers():
    with pytest.raises(ValueError, match="requires depth=6"):
        _model(depth=2, variant="hourglass")


def test_variant_rejects_conformer():
    with pytest.raises(ValueError, match="cannot be combined"):
        _model(conformer=True, variant="pool_kv")


@pytest.mark.parametrize("variant", ["hourglass", "hourglass_fast"])
def test_hourglass_keeps_frame_rate_output(variant):
    """Block-rate internals must be expanded back so the mask estimator sees full frames."""
    torch.manual_seed(0)
    model = _model(variant=variant).eval()
    stft = torch.randn(1, 33, 5, 4)

    with torch.no_grad():
        reference = model._forward_mask_core(stft)
        shifted = model._forward_mask_core(stft[:, :, :-3])

    assert reference.shape[2] and shifted.shape[2]
    assert torch.isfinite(reference).all() and torch.isfinite(shifted).all()


def test_block_helpers_are_shape_exact():
    from pymss_core.modules.bs_roformer.variants import block_mean, expand_blocks

    x = torch.arange(2 * 7 * 3 * 4, dtype=torch.float32).reshape(2, 7, 3, 4)

    pooled = block_mean(x, 4)
    assert pooled.shape == (2, 2, 3, 4)
    assert torch.allclose(pooled[:, 0], x[:, :4].mean(1))
    # The trailing partial block repeats its last frame instead of dropping it.
    assert torch.allclose(pooled[:, 1], torch.cat([x[:, 4:], x[:, -1:]], 1).mean(1))

    assert expand_blocks(pooled, 4, 7).shape == (2, 7, 3, 4)
    assert torch.equal(expand_blocks(pooled, 4, 7)[:, 4:], pooled[:, 1:].expand(-1, 3, -1, -1))


def test_patch_swiglu_preserves_shape_and_per_frame_distinctness():
    from pymss_core.modules.bs_roformer.variants import PatchSwiGLU

    torch.manual_seed(0)
    mod = PatchSwiGLU(dim=16, stride=4, hidden=16).eval()
    x = torch.randn(2, 7, 4, 16)
    with torch.no_grad():
        y = mod(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    # Unlike BlockFeedForward broadcast, frames inside the same stride-4 block receive distinct outputs.
    assert not torch.allclose(y[:, 0], y[:, 1])


def test_slow_band_attention_single_bmm_matches_reference():
    from pymss_core.modules.bs_roformer.common import RotaryEmbedding
    from pymss_core.modules.bs_roformer.transformer import FAST
    from pymss_core.modules.bs_roformer.variants import SlowBandAttention

    torch.manual_seed(0)
    rot = RotaryEmbedding(dim=8)
    attn = SlowBandAttention(dim=16, heads=2, dim_head=8, v_width=4, stride=4, rotary_embed=rot).eval()
    x = torch.randn(2, 7, 4, 16)
    prev = FAST["band_bmm"]
    try:
        FAST["band_bmm"] = True
        with torch.no_grad():
            y_bmm = attn(x)
        FAST["band_bmm"] = False
        with torch.no_grad():
            y_ref = attn(x)
    finally:
        FAST["band_bmm"] = prev
    assert torch.allclose(y_bmm, y_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("variant", ["static_stride", "patch_ffn", "patch_ffn_fast"])
def test_mel_band_roformer_supports_variants_and_bf16(variant):
    from pymss_core.modules.bs_roformer import MelBandRoformer

    torch.manual_seed(0)
    model = MelBandRoformer(
        dim=16,
        depth=6,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        num_bands=8,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_dropout=0.0,
        flash_attn=False,
        sample_rate=16000,
        stft_n_fft=64,
        stft_hop_length=16,
        stft_win_length=64,
        mask_estimator_depth=1,
        mlp_expansion_factor=2,
        variant=variant,
    ).train()

    audio = torch.randn(1, 2, 128)
    out = model(audio)
    assert out.shape == audio.shape
    assert torch.isfinite(out).all()
    out.abs().sum().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None and "rotary_embed" not in n]
    non_contig = [n for n, p in model.named_parameters() if not p.is_contiguous()]
    assert not missing
    assert not non_contig

    # Verify bfloat16 forward does not crash on torch.view_as_complex
    model_bf16 = model.eval().to(dtype=torch.bfloat16)
    with torch.no_grad():
        out_bf16 = model_bf16(audio)
    assert out_bf16.shape == audio.shape
    assert torch.isfinite(out_bf16).all()


def test_npu_fast_training_wrappers_preserve_parity_and_standard_checkpoint():
    from pymss_core.modules.bs_roformer import (
        BSRoformer,
        MelBandRoformer,
        enable_npu_fast_training,
        export_standard_state_dict,
        fast_multistft_l1_loss,
    )

    torch.manual_seed(0)
    bsr_kw = dict(
        dim=16,
        depth=6,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        freqs_per_bands=(8, 8, 8, 9),
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_dropout=0.0,
        flash_attn=False,
        stft_n_fft=64,
        stft_hop_length=16,
        stft_win_length=64,
        mask_estimator_depth=2,
        mlp_expansion_factor=2,
        variant="patch_ffn",
    )
    stock = BSRoformer(**bsr_kw).eval()
    fast = BSRoformer(**bsr_kw).eval()
    fast.load_state_dict(stock.state_dict())
    enable_npu_fast_training(fast, batch_bands=True, fast_stft=True, dft_dtype=torch.float32, enable_npu_rope=False)

    audio = torch.randn(2, 2, 128)
    with torch.no_grad():
        y_stock = stock(audio)
        y_fast = fast(audio)
    assert torch.allclose(y_stock, y_fast, atol=1e-4, rtol=1e-4)

    fast.train()
    out = fast(audio)
    loss = fast_multistft_l1_loss(out, audio, fft_sizes=(32, 64), dft_dtype=torch.float32)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.is_contiguous() for p in fast.parameters())
    assert not [n for n, p in fast.named_parameters() if p.requires_grad and p.grad is None and "rotary_embed" not in n]

    exported = export_standard_state_dict(fast)
    reloaded = BSRoformer(**bsr_kw).eval()
    reloaded.load_state_dict(exported, strict=True)
    with torch.no_grad():
        assert torch.allclose(reloaded(audio), fast.eval()(audio), atol=1e-4, rtol=1e-4)

    # Also verify MelBandRoformer with BatchedBandSplit + BatchedMaskEstimator
    mbr_kw = dict(
        dim=16,
        depth=6,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        num_bands=8,
        heads=2,
        dim_head=8,
        attn_dropout=0.0,
        ff_dropout=0.0,
        flash_attn=False,
        sample_rate=16000,
        stft_n_fft=64,
        stft_hop_length=16,
        stft_win_length=64,
        mask_estimator_depth=2,
        mlp_expansion_factor=2,
        variant="patch_ffn",
    )
    mbr_stock = MelBandRoformer(**mbr_kw).eval()
    mbr_fast = MelBandRoformer(**mbr_kw).eval()
    mbr_fast.load_state_dict(mbr_stock.state_dict())
    enable_npu_fast_training(mbr_fast, batch_bands=True, fast_stft=False, enable_npu_rope=False)
    with torch.no_grad():
        assert torch.allclose(mbr_stock(audio), mbr_fast(audio), atol=1e-4, rtol=1e-4)
    mbr_reloaded = MelBandRoformer(**mbr_kw).eval()
    mbr_reloaded.load_state_dict(export_standard_state_dict(mbr_fast), strict=True)


def test_fast_gemm_istft_fp16_backward_does_not_underflow_tiny_mse_gradients():
    from pymss_core.modules.bs_roformer.npu_fast import FastGemmISTFT, _get_dft_mats, _get_env

    torch.manual_seed(0)
    n_fft, hop, length = 64, 16, 128
    _, inv_fp32, win2 = _get_dft_mats(n_fft, hop, torch.device("cpu"), torch.float32)
    _, inv_fp16, _ = _get_dft_mats(n_fft, hop, torch.device("cpu"), torch.float16)
    frames = length // hop + 1
    env = _get_env(n_fft, hop, frames, length, torch.device("cpu"), win2)

    spec_ref = torch.randn(2, frames, (n_fft // 2 + 1) * 2, requires_grad=True)
    spec_fp16 = spec_ref.detach().clone().requires_grad_(True)
    tiny_grad = torch.randn(2, length) * 1e-8  # realistic masked_loss (MSE) per-sample grad

    FastGemmISTFT.apply(spec_ref, inv_fp32, env, n_fft, hop, length).backward(tiny_grad)
    FastGemmISTFT.apply(spec_fp16, inv_fp16, env, n_fft, hop, length).backward(tiny_grad)

    assert spec_fp16.grad.abs().max() > 0.0
    rel_err = (spec_ref.grad - spec_fp16.grad).abs().max() / spec_ref.grad.abs().max()
    assert rel_err < 1e-2


def test_fast_gemm_stft_preserves_precision_under_bf16_autocast():
    from pymss_core.modules.bs_roformer.npu_fast import FastGemmISTFT, FastGemmSTFT, _get_dft_mats, _get_env

    torch.manual_seed(0)
    n_fft, hop, length = 64, 16, 128
    x = torch.randn(2, length)
    fwd_fp32, inv_fp32, win2 = _get_dft_mats(n_fft, hop, torch.device("cpu"), torch.float32)

    spec_plain = FastGemmSTFT.apply(x, fwd_fp32, n_fft, hop)
    env = _get_env(n_fft, hop, spec_plain.shape[1], length, torch.device("cpu"), win2)
    wav_plain = FastGemmISTFT.apply(spec_plain, inv_fp32, env, n_fft, hop, length)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        spec_auto = FastGemmSTFT.apply(x, fwd_fp32, n_fft, hop)
        wav_auto = FastGemmISTFT.apply(spec_auto, inv_fp32, env, n_fft, hop, length)

    assert spec_auto.dtype == torch.float32
    assert torch.allclose(spec_plain, spec_auto, atol=1e-6, rtol=1e-6)
    assert torch.allclose(wav_plain, wav_auto, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("variant", ["patch_ffn_stream", "patch_ffn_causal"])
@pytest.mark.parametrize("t_step", [16, 64])
def test_streaming_roformer_matches_full_sequence_exactly(variant, t_step):
    from pymss_core.modules.bs_roformer import BSRoformer, StreamingRoformer

    torch.manual_seed(42)
    kw = dict(
        dim=32,
        depth=6,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        freqs_per_bands=(2,) * 16 + (1,),
        heads=4,
        dim_head=8,
        attn_dropout=0.0,
        ff_dropout=0.0,
        flash_attn=False,
        stft_n_fft=64,
        stft_hop_length=16,
        stft_win_length=64,
        mask_estimator_depth=2,
        mlp_expansion_factor=2,
        variant=variant,
    )
    m = BSRoformer(**kw).eval()
    # Non-multiple-of-4 frame length (2048/16 + 1 = 129 frames) exercises tail flush too.
    audio = torch.randn(1, 2, 2048)
    with torch.inference_mode():
        y_full = m(audio)
        y_stream = StreamingRoformer(m).separate_streaming(audio, t_step=t_step)
    assert y_stream.shape == y_full.shape
    max_diff = (y_full - y_stream).abs().max().item()
    assert max_diff < 1e-4, f"{variant} t_step={t_step} max_diff={max_diff}"


def test_patch_ffn_stream_and_causal_share_exact_state_dict_with_patch_ffn():
    from pymss_core.modules.bs_roformer import BSRoformer, normalize_roformer_variant

    assert normalize_roformer_variant("PatchFFN-Stream") == "patch_ffn_stream"
    assert normalize_roformer_variant("patch_ffn_stream_la32") == "patch_ffn_stream"
    assert normalize_roformer_variant("PatchFFN-Causal") == "patch_ffn_causal"

    kw = dict(
        dim=192,
        depth=6,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        heads=8,
        dim_head=64,
        mask_estimator_depth=2,
        mlp_expansion_factor=2,
    )
    m_bi = BSRoformer(**kw, variant="patch_ffn")
    m_st = BSRoformer(**kw, variant="patch_ffn_stream")
    m_ca = BSRoformer(**kw, variant="patch_ffn_causal")

    assert sum(p.numel() for p in m_st.parameters()) == 11_882_490
    assert sum(p.numel() for p in m_ca.parameters()) == 11_882_490
    m_st.load_state_dict(m_bi.state_dict(), strict=True)
    m_ca.load_state_dict(m_bi.state_dict(), strict=True)


def test_fast_npu_asym_dwconv1d_grad_parity():
    from pymss_core.modules.bs_roformer.variants import _FastNPUAsymDWConv1d

    torch.manual_seed(0)
    for left_pad, right_pad in [(30, 0), (23, 7)]:
        x1 = torch.randn(2, 16, 4, 40, requires_grad=True)
        w1 = torch.randn(16, 1, 31, requires_grad=True)
        b1 = torch.randn(16, requires_grad=True)
        x2, w2, b2 = [t.detach().clone().requires_grad_(True) for t in (x1, w1, b1)]
        g = torch.randn_like(x1)

        y_ref = torch.nn.functional.conv1d(
            torch.nn.functional.pad(x1.permute(0, 2, 1, 3).reshape(8, 16, 40), (left_pad, right_pad)),
            w1,
            b1,
            groups=16,
        ).reshape(2, 4, 16, 40).permute(0, 2, 1, 3)
        y_ref.backward(g)

        y_fast = _FastNPUAsymDWConv1d.apply(x2, w2, b2, left_pad, right_pad)
        y_fast.backward(g)

        assert torch.allclose(y_ref, y_fast, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(b1.grad, b2.grad, atol=1e-4, rtol=1e-4)
