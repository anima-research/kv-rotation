"""Tier 0 — exact RoPE re-rotation of stored (pre-rotated) keys.

In vLLM/SGLang *and* in HF transformers, RoPE is applied to keys **before** they are
written to the KV cache (the attention kernel reads keys as-is). So the cached key for
a token at absolute position ``p`` is ``R(p) k`` where ``R(p)`` is the block-diagonal
rotary rotation by angle ``p * inv_freq_i`` in each 2-D channel pair.

To move that token to a new position ``p'`` we must left-multiply the stored key by
``R(p' - p)``. This is exact **iff** the per-dimension angle is linear in position, i.e.
``inv_freq`` does not depend on position — which holds for standard RoPE and for the
*static* llama3 frequency rescaling (it rescales ``inv_freq`` per-dimension, not per
position). It does **not** hold for dynamic-NTK schemes where the base changes with the
running sequence length; we guard against that in :func:`assert_rotation_homomorphism`.

Values are position-free and are never touched.

The rotation here is the *positional* part only. It is bit-exact. The residual
*content* drift (survivor KV still encodes the evicted tokens) is what the measurement
harness quantifies — that is the approximate part, and it is intentionally separate.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def default_inv_freq(head_dim: int, theta: float, *, device=None) -> Tensor:
    """Standard RoPE inverse frequencies, shape ``[head_dim // 2]`` (float32)."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    return 1.0 / (theta ** (idx / head_dim))


def llama3_inv_freq(
    head_dim: int,
    theta: float,
    *,
    factor: float,
    low_freq_factor: float,
    high_freq_factor: float,
    original_max_position_embeddings: int,
    device=None,
) -> Tensor:
    """llama3 ('rope_type': 'llama3') static frequency rescaling.

    Mirrors transformers' ``_compute_llama3_parameters``. Static per-dimension, so the
    R(p)-is-linear-in-p property still holds and re-rotation stays exact.
    """
    inv_freq = default_inv_freq(head_dim, theta, device=device)
    old_ctx = original_max_position_embeddings
    low_freq_wavelen = old_ctx / low_freq_factor
    high_freq_wavelen = old_ctx / high_freq_factor
    wavelen = 2 * math.pi / inv_freq

    inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * inv_freq_llama / factor + smooth * inv_freq_llama
    is_medium = (~(wavelen < high_freq_wavelen)) & (~(wavelen > low_freq_wavelen))
    return torch.where(is_medium, smoothed, inv_freq_llama)


def rotate_half(x: Tensor, *, interleaved: bool = False) -> Tensor:
    """Apply the 90-degree quarter-turn J to 2-D rotary pairs along the last dim.

    - ``interleaved=False`` (HF half-split convention): pairs dim ``i`` with ``i + d/2``,
      mapping ``(x_i, x_{i + d/2}) -> (-x_{i + d/2}, x_i)``.
    - ``interleaved=True`` (RoFormer / GPT-J / original Llama convention): pairs adjacent
      dims ``(2i, 2i + 1)``, mapping ``(x_{2i}, x_{2i+1}) -> (-x_{2i+1}, x_{2i})``.
    """
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"rotary dimension must be even, got {d}")
    if interleaved:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        return torch.stack((-x_odd, x_even), dim=-1).reshape_as(x)
    half = d // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _cos_sin(
    delta_pos: Tensor, inv_freq: Tensor, *, interleaved: bool = False
) -> tuple[Tensor, Tensor]:
    """cos/sin for angle ``delta_pos[:, None] * inv_freq[None, :]``, shape ``[S, rotary_dim]``."""
    freqs = torch.outer(delta_pos.to(torch.float32), inv_freq.to(torch.float32))  # [S, r/2]
    if interleaved:
        emb = freqs.repeat_interleave(2, dim=-1)  # [S, r]: [f0, f0, f1, f1, ...]
    else:
        emb = torch.cat((freqs, freqs), dim=-1)  # [S, r]: [f0, f1, ..., f0, f1, ...]
    return emb.cos(), emb.sin()


def _resolve_rotary_dim(
    head_dim: int,
    inv_freq: Tensor,
    *,
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
) -> int:
    """Resolve and validate the rotary channel count for full or partial RoPE."""
    if rotary_dim is not None and partial_rotary_factor is not None:
        expected = int(round(head_dim * partial_rotary_factor))
        if rotary_dim != expected:
            raise ValueError(
                f"conflicting rotary_dim={rotary_dim} and "
                f"partial_rotary_factor={partial_rotary_factor} for head_dim={head_dim}"
            )
    if rotary_dim is not None:
        rdim = int(rotary_dim)
    elif partial_rotary_factor is not None:
        if not (0.0 <= partial_rotary_factor <= 1.0):
            raise ValueError(
                f"partial_rotary_factor must be in [0, 1], got {partial_rotary_factor}"
            )
        rdim = int(round(head_dim * partial_rotary_factor))
    else:
        rdim = int(inv_freq.shape[0]) * 2

    if rdim < 0 or rdim > head_dim or (rdim % 2 != 0):
        raise ValueError(
            f"rotary_dim must be even and in [0, {head_dim}], got {rdim}"
        )
    if rdim > 0 and int(inv_freq.shape[0]) * 2 != rdim:
        raise ValueError(
            f"inv_freq length {inv_freq.shape[0]} gives rotary_dim={inv_freq.shape[0] * 2}, "
            f"expected rotary_dim={rdim}"
        )
    return rdim


def reindex_keys(
    key: Tensor,
    delta_pos: Tensor,
    inv_freq: Tensor,
    *,
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    interleaved: bool = False,
) -> Tensor:
    """Apply an additional RoPE rotation of ``delta_pos`` (per token) to already-rotated keys.

    Supports both full and partial RoPE (rotating ``key[..., :rotary_dim]`` and leaving
    pass-through channels ``key[..., rotary_dim:]`` untouched) and both HF half-split
    (``interleaved=False``) and interleaved (``interleaved=True``) channel pairings.

    Args:
        key: ``[..., S, head_dim]`` (e.g. ``[batch, kv_heads, S, head_dim]``), already
            rotated at its original positions.
        delta_pos: ``[S]`` = ``new_pos - old_pos`` per token (negative shifts earlier).
        inv_freq: ``[rotary_dim // 2]`` — the *same* frequencies the model used at storage.
        rotary_dim: Optional explicit number of leading channels to rotate (even,
            ``<= head_dim``). If omitted (and ``partial_rotary_factor`` is None),
            inferred from ``2 * inv_freq.shape[0]``.
        partial_rotary_factor: Optional fraction in ``[0, 1]`` of ``head_dim`` that uses
            RoPE (e.g. ``0.25`` or ``0.5`` for GPT-NeoX / Phi / GLM partial RoPE).
        interleaved: If ``True``, rotate adjacent pairs ``(2i, 2i+1)``; if ``False``
            (default), rotate HF half-split pairs ``(i, i + rotary_dim // 2)``.

    Returns:
        Keys re-rotated to their new positions, same shape/dtype as ``key``.
    """
    if key.shape[-2] != delta_pos.shape[0]:
        raise ValueError(
            f"delta_pos length {delta_pos.shape[0]} != key seq dim {key.shape[-2]}"
        )
    head_dim = key.shape[-1]
    rdim = _resolve_rotary_dim(
        head_dim,
        inv_freq,
        rotary_dim=rotary_dim,
        partial_rotary_factor=partial_rotary_factor,
    )
    if rdim == 0:
        return key.clone()

    cos, sin = _cos_sin(
        delta_pos.to(key.device), inv_freq.to(key.device), interleaved=interleaved
    )  # [S, rdim]
    while cos.dim() < key.dim():  # broadcast over batch / heads
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)

    # Compute in float32 for numerical fidelity, then cast back.
    if rdim == head_dim:
        kf = key.float()
        out = kf * cos + rotate_half(kf, interleaved=interleaved) * sin
        return out.to(key.dtype)

    k_rot = key[..., :rdim].float()
    k_pass = key[..., rdim:]
    out_rot = (k_rot * cos + rotate_half(k_rot, interleaved=interleaved) * sin).to(key.dtype)
    return torch.cat((out_rot, k_pass), dim=-1)


def assert_rotation_homomorphism(
    inv_freq: Tensor,
    *,
    head_dim: int | None = None,
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    interleaved: bool = False,
    atol: float = 1e-5,
) -> None:
    """Sanity check that R(a)·R(b) == R(a+b) for these frequencies.

    This is what makes ``reindex_keys`` exact. It holds for static RoPE/llama3
    (full or partial, half-split or interleaved) and would fail loudly for a
    frequency table that secretly depends on position.
    """
    rdim = int(inv_freq.shape[0]) * 2
    d = head_dim if head_dim is not None else rdim
    k = torch.randn(1, 1, 3, d, dtype=torch.float32)
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])
    kw = dict(
        rotary_dim=rotary_dim,
        partial_rotary_factor=partial_rotary_factor,
        interleaved=interleaved,
    )
    lhs = reindex_keys(reindex_keys(k, a, inv_freq, **kw), b, inv_freq, **kw)
    rhs = reindex_keys(k, a + b, inv_freq, **kw)
    if not torch.allclose(lhs, rhs, atol=atol):
        raise AssertionError(
            "RoPE frequencies are not a rotation homomorphism — re-rotation would be "
            "inexact (dynamic-NTK scaling?). Max err="
            f"{(lhs - rhs).abs().max().item():.3e}"
        )
