"""Tier 0 proof: re-rotating stored keys is bit-exact for the positional component."""

from __future__ import annotations

import pytest
import torch

from kvrot.rope import (
    assert_rotation_homomorphism,
    default_inv_freq,
    llama3_inv_freq,
    reindex_keys,
    rotate_half,
)

HEAD_DIM = 128
THETA = 500000.0


def _inv_freq():
    return default_inv_freq(HEAD_DIM, THETA)


def test_rotate_half_preserves_norm():
    x = torch.randn(2, 3, 5, HEAD_DIM)
    # [x, rotate_half(x)] is an orthogonal transform of each 2-D pair → norm preserved
    inv = _inv_freq()
    delta = torch.full((5,), 7.0)
    y = reindex_keys(x, delta, inv)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4)


def test_compose_shift_equals_single_rotation():
    """R(-k)·R(p) == R(p-k): re-rotating a stored key matches rotating from scratch."""
    inv = _inv_freq()
    k0 = torch.randn(1, 8, 16, HEAD_DIM)  # unrotated
    pos = torch.arange(16, dtype=torch.float32)
    stored = reindex_keys(k0, pos, inv)  # rotate at original positions

    k = 5
    new_pos = pos - k
    reindexed = reindex_keys(stored, torch.full((16,), float(-k)), inv)
    from_scratch = reindex_keys(k0, new_pos, inv)
    assert torch.allclose(reindexed, from_scratch, atol=1e-5)


def test_inverse_recovers_original():
    inv = _inv_freq()
    k0 = torch.randn(1, 4, 10, HEAD_DIM)
    pos = torch.arange(10, dtype=torch.float32) + 3
    stored = reindex_keys(k0, pos, inv)
    recovered = reindex_keys(stored, -pos, inv)
    assert torch.allclose(recovered, k0, atol=1e-5)


def test_homomorphism_holds_for_default_and_llama3():
    assert_rotation_homomorphism(default_inv_freq(HEAD_DIM, THETA))
    assert_rotation_homomorphism(
        llama3_inv_freq(
            HEAD_DIM,
            THETA,
            factor=32.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            original_max_position_embeddings=8192,
        )
    )


def test_partial_rope_rotary_dim_and_factor():
    """Partial RoPE rotates only [:rotary_dim] and leaves pass-through channels bit-exact."""
    torch.manual_seed(11)
    head_dim = 128
    rotary_dim = 64  # partial_rotary_factor = 0.5
    inv_partial = default_inv_freq(rotary_dim, THETA)
    k0 = torch.randn(2, 4, 12, head_dim)
    pos = torch.arange(12, dtype=torch.float32)

    out_explicit = reindex_keys(k0, pos, inv_partial, rotary_dim=rotary_dim)
    out_factor = reindex_keys(k0, pos, inv_partial, partial_rotary_factor=0.5)
    out_inferred = reindex_keys(k0, pos, inv_partial)

    assert torch.equal(out_explicit, out_factor)
    assert torch.equal(out_explicit, out_inferred)

    # Pass-through channels [rotary_dim:] are bit-identical
    assert torch.equal(out_explicit[..., rotary_dim:], k0[..., rotary_dim:])
    # Rotary channels changed and preserve norm
    assert not torch.allclose(out_explicit[..., :rotary_dim], k0[..., :rotary_dim])
    assert torch.allclose(out_explicit.norm(dim=-1), k0.norm(dim=-1), atol=1e-4)

    # Homomorphism R(a)·R(b) == R(a+b) and exact inverse R(-p)·R(p) == I
    assert_rotation_homomorphism(inv_partial, head_dim=head_dim, rotary_dim=rotary_dim)
    assert_rotation_homomorphism(inv_partial, head_dim=head_dim, partial_rotary_factor=0.5)
    recovered = reindex_keys(out_explicit, -pos, inv_partial, rotary_dim=rotary_dim)
    assert torch.allclose(recovered, k0, atol=1e-5)

    # Inner-product shift invariance <R(d)q, R(d)k> == <q, k>
    q0 = torch.randn(2, 4, 12, head_dim)
    delta = torch.linspace(-5.0, 7.0, 12)
    q_rot = reindex_keys(q0, delta, inv_partial, rotary_dim=rotary_dim)
    k_rot = reindex_keys(k0, delta, inv_partial, rotary_dim=rotary_dim)
    assert torch.allclose((q_rot * k_rot).sum(dim=-1), (q0 * k0).sum(dim=-1), atol=1e-4)


def test_interleaved_rope_homomorphism_and_equivalence():
    """Interleaved RoPE (2i, 2i+1) satisfies exact SO(2) geometry, homomorphism,
    and permutation-equivalence to HF half-split RoPE (both full and partial)."""
    torch.manual_seed(23)
    head_dim = 64
    inv_full = default_inv_freq(head_dim, THETA)
    k0 = torch.randn(2, 3, 10, head_dim)
    pos = torch.arange(10, dtype=torch.float32)

    # rotate_half(interleaved=True) maps (x0, x1, x2, x3) -> (-x1, x0, -x3, x2)
    probe = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert torch.equal(
        rotate_half(probe, interleaved=True),
        torch.tensor([[-2.0, 1.0, -4.0, 3.0]]),
    )

    # Exact group homomorphism & inverse (full interleaved)
    assert_rotation_homomorphism(inv_full, interleaved=True)
    rotated = reindex_keys(k0, pos, inv_full, interleaved=True)
    assert torch.allclose(rotated.norm(dim=-1), k0.norm(dim=-1), atol=1e-4)
    recovered = reindex_keys(rotated, -pos, inv_full, interleaved=True)
    assert torch.allclose(recovered, k0, atol=1e-5)

    # Permutation equivalence between half-split and interleaved:
    # permute (x_even, x_odd) -> [x_even || x_odd], apply half-split, unpermute back
    k_split = torch.cat((k0[..., 0::2], k0[..., 1::2]), dim=-1)
    rot_split = reindex_keys(k_split, pos, inv_full, interleaved=False)
    half = head_dim // 2
    rot_reinterleaved = torch.stack((rot_split[..., :half], rot_split[..., half:]), dim=-1).reshape_as(k0)
    assert torch.allclose(rotated, rot_reinterleaved, atol=1e-5)

    # Partial + interleaved combined
    rdim = 32
    inv_part = default_inv_freq(rdim, THETA)
    assert_rotation_homomorphism(inv_part, head_dim=head_dim, rotary_dim=rdim, interleaved=True)
    out_pi = reindex_keys(k0, pos, inv_part, partial_rotary_factor=0.5, interleaved=True)
    assert torch.equal(out_pi[..., rdim:], k0[..., rdim:])
    assert torch.allclose(out_pi.norm(dim=-1), k0.norm(dim=-1), atol=1e-4)


def test_partial_rope_validation_errors():
    inv_32 = default_inv_freq(32, THETA)
    k = torch.randn(1, 2, 4, 64)
    delta = torch.arange(4, dtype=torch.float32)

    with pytest.raises(ValueError, match="conflicting"):
        reindex_keys(k, delta, inv_32, rotary_dim=32, partial_rotary_factor=0.25)
    with pytest.raises(ValueError, match="inv_freq length"):
        reindex_keys(k, delta, inv_32, rotary_dim=64)
    with pytest.raises(ValueError, match="rotary_dim must be even"):
        reindex_keys(k, delta, inv_32, rotary_dim=31)
