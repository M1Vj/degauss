"""Core mathematical tests for RoPE-equivariant KV degaussing, spherical steering, and control invariants."""

from __future__ import annotations

import pytest
import torch
from transformers import Gemma2Config, LlamaConfig, Olmo2Config
from transformers.models.gemma2.modeling_gemma2 import (
    Gemma2RotaryEmbedding,
    apply_rotary_pos_emb as gemma2_apply_rope,
)
from transformers.models.llama.modeling_llama import (
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb as llama_apply_rope,
)
from transformers.models.olmo2.modeling_olmo2 import (
    Olmo2RotaryEmbedding,
    apply_rotary_pos_emb as olmo2_apply_rope,
)

from degauss.controls import (
    build_covariance_matched_random_subspace,
    build_layer_mismatched_layers,
    build_layer_mismatched_subspace,
    build_norm_matched_random_kv_perturbation,
    build_orthogonal_subspace,
)
from degauss.kv_degauss import KVSubspaceSpec
from degauss.rope_utils import (
    apply_rope_fp32,
    compute_position_ids,
    degauss_key_tensor,
    degauss_value_tensor,
    get_rope_cos_sin,
    naive_post_rope_degauss_key,
    unrotate_rope_fp32,
)
from degauss.steering import apply_spherical_rotation


def _synthetic_cos_sin(position_ids: torch.Tensor, head_dim: int, theta: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact RoPE (cos, sin) of shape (B, 1, S, head_dim) computed via fp64 phase angles for shift accuracy."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim)))
    freqs = torch.einsum("bs,d->bsd", position_ids.to(dtype=torch.float64), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype=torch.float32).unsqueeze(1), emb.sin().to(dtype=torch.float32).unsqueeze(1)


def _rand_orthonormal(shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    if len(shape) == 2:
        q, _ = torch.linalg.qr(torch.randn(shape, generator=gen, dtype=torch.float32), mode="reduced")
        return q
    if len(shape) == 3:
        heads = []
        for _ in range(shape[0]):
            q, _ = torch.linalg.qr(torch.randn(shape[1:], generator=gen, dtype=torch.float32), mode="reduced")
            heads.append(q)
        return torch.stack(heads, dim=0)
    raise ValueError(shape)


def test_rope_equivariant_key_degauss() -> None:
    """Exact 7-assertion RoPE-equivariant key degaussing mathematical contract."""
    gen = torch.Generator().manual_seed(20261204)

    # ------------------------------------------------------------------
    # Assertion 1: State Position-Shift Equivariance (Delta in {1, 17, 4096})
    # for BOTH joint flattened (H_kv * d_head) and per-head (d_head) subspaces.
    # ------------------------------------------------------------------
    bsz, h_kv, seq_len, head_dim, rank = 2, 4, 8, 64, 4
    k_pre = torch.randn((bsz, h_kv, seq_len, head_dim), generator=gen, dtype=torch.float32)
    pos_t = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, -1) + 5
    cos_t, sin_t = _synthetic_cos_sin(pos_t, head_dim)
    k_rot_t = apply_rope_fp32(k_pre, cos_t, sin_t)

    for mode in ("joint", "per_head"):
        if mode == "joint":
            U = _rand_orthonormal((h_kv * head_dim, rank), gen)
            k_base = torch.randn((h_kv * head_dim,), generator=gen, dtype=torch.float32)
        else:
            U = _rand_orthonormal((h_kv, head_dim, rank), gen)
            k_base = torch.randn((h_kv, head_dim), generator=gen, dtype=torch.float32)

        deg_t = degauss_key_tensor(k_rot_t, cos_t, sin_t, U, k_base, gamma=0.75, mode=mode)

        for delta in (1, 17, 4096):
            pos_td = pos_t + delta
            cos_td, sin_td = _synthetic_cos_sin(pos_td, head_dim)
            cos_d, sin_d = _synthetic_cos_sin(torch.full_like(pos_t, delta), head_dim)

            k_rot_td = apply_rope_fp32(k_pre, cos_td, sin_td)
            lhs = degauss_key_tensor(k_rot_td, cos_td, sin_td, U, k_base, gamma=0.75, mode=mode)
            rhs = apply_rope_fp32(deg_t, cos_d, sin_d)
            err = float((lhs - rhs).abs().max().item())
            assert err <= 1e-5, f"Assertion 1 failed (mode={mode}, delta={delta}): max_err={err}"

    # ------------------------------------------------------------------
    # Assertion 2: End-to-End GQA Attention-Logit Shift Invariance across
    # all 6 GQA ratios (12/2, 28/4, 40/8, 32/8, 32/32, 16/8) & head_dim in {128, 256}.
    # ------------------------------------------------------------------
    gqa_configs = [
        (12, 2, 128),
        (28, 4, 128),
        (40, 8, 128),
        (32, 8, 128),
        (32, 32, 128),
        (16, 8, 256),
    ]
    s_k, s_q = 6, 4
    pos_k = torch.arange(s_k, dtype=torch.long).unsqueeze(0)
    pos_q = torch.arange(s_q, dtype=torch.long).unsqueeze(0) + s_k
    delta_shift = 513

    for h_q, h_k, d_h in gqa_configs:
        group = h_q // h_k
        k_pre_gqa = torch.randn((1, h_k, s_k, d_h), generator=gen, dtype=torch.float32)
        q_pre_gqa = torch.randn((1, h_q, s_q, d_h), generator=gen, dtype=torch.float32)
        U_gqa = _rand_orthonormal((h_k * d_h, 4), gen)
        base_gqa = torch.randn((h_k * d_h,), generator=gen, dtype=torch.float32)

        cos_k, sin_k = _synthetic_cos_sin(pos_k, d_h)
        cos_q, sin_q = _synthetic_cos_sin(pos_q, d_h)
        cos_kd, sin_kd = _synthetic_cos_sin(pos_k + delta_shift, d_h)
        cos_qd, sin_qd = _synthetic_cos_sin(pos_q + delta_shift, d_h)

        k_deg = degauss_key_tensor(apply_rope_fp32(k_pre_gqa, cos_k, sin_k), cos_k, sin_k, U_gqa, base_gqa, gamma=1.0, mode="joint")
        k_deg_d = degauss_key_tensor(apply_rope_fp32(k_pre_gqa, cos_kd, sin_kd), cos_kd, sin_kd, U_gqa, base_gqa, gamma=1.0, mode="joint")

        q_rot = apply_rope_fp32(q_pre_gqa, cos_q, sin_q)
        q_rot_d = apply_rope_fp32(q_pre_gqa, cos_qd, sin_qd)

        k_exp = k_deg.repeat_interleave(group, dim=1)
        k_exp_d = k_deg_d.repeat_interleave(group, dim=1)

        scale = d_h ** -0.5
        logits_base = torch.einsum("bhqd,bhkd->bhqk", q_rot, k_exp) * scale
        logits_shift = torch.einsum("bhqd,bhkd->bhqk", q_rot_d, k_exp_d) * scale
        logit_err = float((logits_shift - logits_base).abs().max().item())
        assert logit_err <= 1e-5, f"Assertion 2 failed for GQA {h_q}/{h_k} d={d_h}: err={logit_err}"

    # ------------------------------------------------------------------
    # Assertion 3: Non-Vacuity Negative Control — naive post-RoPE projection
    # MUST violate Assertion 2 by > 1e-2 for random orthonormal U.
    # ------------------------------------------------------------------
    h_q_nc, h_k_nc, d_nc = 8, 2, 128
    k_pre_nc = torch.randn((1, h_k_nc, 6, d_nc), generator=gen, dtype=torch.float32)
    q_pre_nc = torch.randn((1, h_q_nc, 4, d_nc), generator=gen, dtype=torch.float32)
    U_nc = _rand_orthonormal((h_k_nc * d_nc, 8), gen)
    base_nc = torch.randn((h_k_nc * d_nc,), generator=gen, dtype=torch.float32)

    cos_k, sin_k = _synthetic_cos_sin(pos_k, d_nc)
    cos_q, sin_q = _synthetic_cos_sin(pos_q, d_nc)
    cos_kd, sin_kd = _synthetic_cos_sin(pos_k + 17, d_nc)
    cos_qd, sin_qd = _synthetic_cos_sin(pos_q + 17, d_nc)

    k_naive = naive_post_rope_degauss_key(apply_rope_fp32(k_pre_nc, cos_k, sin_k), U_nc, base_nc, gamma=1.0, mode="joint")
    k_naive_d = naive_post_rope_degauss_key(apply_rope_fp32(k_pre_nc, cos_kd, sin_kd), U_nc, base_nc, gamma=1.0, mode="joint")
    q_nc = apply_rope_fp32(q_pre_nc, cos_q, sin_q)
    q_nc_d = apply_rope_fp32(q_pre_nc, cos_qd, sin_qd)

    naive_logits = torch.einsum("bhqd,bhkd->bhqk", q_nc, k_naive.repeat_interleave(4, dim=1))
    naive_logits_d = torch.einsum("bhqd,bhkd->bhqk", q_nc_d, k_naive_d.repeat_interleave(4, dim=1))
    naive_err = float((naive_logits_d - naive_logits).abs().max().item())
    assert naive_err > 1e-2, f"Assertion 3 failed: naive post-RoPE violation too small ({naive_err})"

    # ------------------------------------------------------------------
    # Assertion 4: Exact gamma=0 Bit-for-Bit Identity (bf16 Guard)
    # ------------------------------------------------------------------
    k_bf16 = k_rot_t.to(dtype=torch.bfloat16)
    U_joint = _rand_orthonormal((h_kv * head_dim, rank), gen)
    base_joint = torch.randn((h_kv * head_dim,), generator=gen, dtype=torch.float32)
    k_zero = degauss_key_tensor(k_bf16, cos_t, sin_t, U_joint, base_joint, gamma=0.0, mode="joint")
    assert torch.equal(k_zero, k_bf16), "Assertion 4 failed: gamma=0.0 is not bit-exact in bf16"
    v_zero = degauss_value_tensor(k_bf16, U_joint, base_joint, gamma=0.0, mode="joint")
    assert torch.equal(v_zero, k_bf16), "Assertion 4 failed: value gamma=0.0 is not bit-exact in bf16"

    # ------------------------------------------------------------------
    # Assertion 5: Exact Idempotence (gamma = 1.0)
    # ------------------------------------------------------------------
    for mode in ("joint", "per_head"):
        if mode == "joint":
            U_m = _rand_orthonormal((h_kv * head_dim, rank), gen)
            b_m = torch.randn((h_kv * head_dim,), generator=gen, dtype=torch.float32)
        else:
            U_m = _rand_orthonormal((h_kv, head_dim, rank), gen)
            b_m = torch.randn((h_kv, head_dim), generator=gen, dtype=torch.float32)

        once = degauss_key_tensor(k_rot_t, cos_t, sin_t, U_m, b_m, gamma=1.0, mode=mode)
        twice = degauss_key_tensor(once, cos_t, sin_t, U_m, b_m, gamma=1.0, mode=mode)
        idem_err = float((twice - once).abs().max().item())
        assert idem_err <= 1e-5, f"Assertion 5 failed (mode={mode}): idem_err={idem_err}"

        v_once = degauss_value_tensor(k_pre, U_m, b_m, gamma=1.0, mode=mode)
        v_twice = degauss_value_tensor(v_once, U_m, b_m, gamma=1.0, mode=mode)
        assert float((v_twice - v_once).abs().max().item()) <= 1e-5

    # ------------------------------------------------------------------
    # Assertion 6: Fixed-Point & Orthogonal-Complement Invariance
    # ------------------------------------------------------------------
    U_fp = _rand_orthonormal((h_kv * head_dim, rank), gen)
    base_fp = torch.randn((h_kv * head_dim,), generator=gen, dtype=torch.float32)
    # Fixed point R(t) k_base_pre
    base_4d = base_fp.view(1, 1, h_kv, head_dim).transpose(1, 2).expand(bsz, h_kv, seq_len, head_dim).contiguous()
    k_fp_rot = apply_rope_fp32(base_4d, cos_t, sin_t)
    k_fp_out = degauss_key_tensor(k_fp_rot, cos_t, sin_t, U_fp, base_fp, gamma=1.0, mode="joint")
    assert float((k_fp_out - k_fp_rot).abs().max().item()) <= 1e-5

    # Orthogonal complement R(t)(k_base_pre + v_perp) where U^T v_perp = 0
    raw_v = torch.randn((bsz, seq_len, h_kv * head_dim), generator=gen, dtype=torch.float32)
    v_perp = raw_v - (raw_v @ U_fp) @ U_fp.T
    assert float((v_perp @ U_fp).abs().max().item()) <= 1e-5
    k_orth_pre = (base_fp.view(1, 1, -1) + v_perp).view(bsz, seq_len, h_kv, head_dim).transpose(1, 2).contiguous()
    k_orth_rot = apply_rope_fp32(k_orth_pre, cos_t, sin_t)
    k_orth_out = degauss_key_tensor(k_orth_rot, cos_t, sin_t, U_fp, base_fp, gamma=1.0, mode="joint")
    assert float((k_orth_out - k_orth_rot).abs().max().item()) <= 1e-5

    # ------------------------------------------------------------------
    # Assertion 7: Model-Native HF rotary_emb & Left-Padding Fidelity
    # (Llama-3.1 rope_type="llama3", Gemma-2 head_dim=256, OLMo-2)
    # ------------------------------------------------------------------
    attn_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    pos_ids = compute_position_ids(attn_mask, past_len=0)
    assert torch.equal(pos_ids[0], torch.tensor([0, 0, 0, 0, 1, 2, 3, 4]))
    assert torch.equal(pos_ids[1], torch.tensor([0, 0, 1, 2, 3, 4, 5, 6]))

    # Add large offset (past_len=4096) to test long-context Llama-3 scaled frequencies too
    pos_ids_long = compute_position_ids(attn_mask, past_len=4096)
    assert int(pos_ids_long[0, 3].item()) == 4096
    assert int(pos_ids_long[0, 0].item()) == 0

    llama_cfg = LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        rope_theta=500_000.0,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    )
    gemma2_cfg = Gemma2Config(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=256,
        rope_theta=10_000.0,
    )
    olmo2_cfg = Olmo2Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        rope_theta=500_000.0,
    )

    native_cases = [
        ("llama3.1", LlamaRotaryEmbedding(config=llama_cfg), llama_apply_rope, 128),
        ("gemma2", Gemma2RotaryEmbedding(config=gemma2_cfg), gemma2_apply_rope, 256),
        ("olmo2", Olmo2RotaryEmbedding(config=olmo2_cfg), olmo2_apply_rope, 128),
    ]
    for name, rotary_mod, hf_apply_fn, d_h in native_cases:
        for pids in (pos_ids, pos_ids_long):
            cos_native, sin_native = get_rope_cos_sin(rotary_mod, pids, head_dim=d_h, dtype=torch.float32)
            assert cos_native.shape == (2, 1, 8, d_h), f"{name} unexpected cos shape {cos_native.shape}"

            k_sample = torch.randn((2, 2, 8, d_h), generator=gen, dtype=torch.float32)
            q_sample = torch.randn((2, 2, 8, d_h), generator=gen, dtype=torch.float32)

            # Verify exact recovery against HF's own apply_rotary_pos_emb
            cos_3d = cos_native.squeeze(1)
            sin_3d = sin_native.squeeze(1)
            _, k_hf_rot = hf_apply_fn(q_sample, k_sample, cos_3d, sin_3d)
            k_recovered = unrotate_rope_fp32(k_hf_rot, cos_native, sin_native)
            rec_err = float((k_recovered - k_sample).abs().max().item())
            assert rec_err < 1e-5, f"Assertion 7 failed on {name}: rec_err={rec_err}"

            # Also verify apply_rope_fp32 matches HF's apply_rotary_pos_emb
            k_ours_rot = apply_rope_fp32(k_sample, cos_native, sin_native)
            match_err = float((k_ours_rot - k_hf_rot).abs().max().item())
            assert match_err < 1e-5, f"Assertion 7 apply mismatch on {name}: match_err={match_err}"


def test_token_mask_preserves_unmasked_tokens_bit_exact() -> None:
    gen = torch.Generator().manual_seed(7)
    bsz, h_kv, seq_len, head_dim = 2, 2, 6, 32
    pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    cos, sin = _synthetic_cos_sin(pos, head_dim)
    k_bf16 = torch.randn((bsz, h_kv, seq_len, head_dim), generator=gen, dtype=torch.bfloat16)
    v_bf16 = torch.randn((bsz, h_kv, seq_len, head_dim), generator=gen, dtype=torch.bfloat16)
    U = _rand_orthonormal((h_kv * head_dim, 4), gen)
    base = torch.randn((h_kv * head_dim,), generator=gen, dtype=torch.float32)

    mask = torch.tensor([[True, True, False, False, False, False], [False, False, True, True, False, False]])
    k_out = degauss_key_tensor(k_bf16, cos, sin, U, base, gamma=1.0, mode="joint", token_mask=mask)
    v_out = degauss_value_tensor(v_bf16, U, base, gamma=1.0, mode="joint", token_mask=mask)

    # Unmasked positions must remain bit-exact
    for b in range(bsz):
        for s in range(seq_len):
            if not mask[b, s]:
                assert torch.equal(k_out[b, :, s, :], k_bf16[b, :, s, :])
                assert torch.equal(v_out[b, :, s, :], v_bf16[b, :, s, :])


@pytest.mark.parametrize("theta", [-2.3, -0.5, 0.0, 0.15, 0.75, 1.5707963, 3.1415926])
def test_apply_spherical_rotation_preserves_norm(theta: float) -> None:
    gen = torch.Generator().manual_seed(123)
    h = torch.randn((3, 5, 64), generator=gen, dtype=torch.float32)
    d = torch.randn((64,), generator=gen, dtype=torch.float32)
    h_rot = apply_spherical_rotation(h, d, theta=theta)

    norm_before = h.norm(p=2, dim=-1)
    norm_after = h_rot.norm(p=2, dim=-1)
    assert torch.allclose(norm_after, norm_before, atol=1e-5, rtol=1e-5)

    if theta == 0.0:
        assert torch.equal(h_rot, h)
    elif 0.0 < theta < 1.5:
        # Rotating toward d should strictly increase alignment with d
        u = d / d.norm(p=2)
        cos_before = ((h / norm_before.unsqueeze(-1)) * u).sum(dim=-1)
        cos_after = ((h_rot / norm_after.unsqueeze(-1)) * u).sum(dim=-1)
        assert bool((cos_after > cos_before).all().item())


def test_controls_orthogonality_norm_matching_and_layer_mismatch() -> None:
    gen = torch.Generator().manual_seed(99)
    u_k = _rand_orthonormal((64, 4), gen)
    u_v = _rand_orthonormal((64, 4), gen)
    spec = KVSubspaceSpec(
        layers=[10, 11],
        rank=4,
        mode="joint",
        num_kv_heads=2,
        head_dim=32,
        U_k_pre={10: u_k, 11: u_k},
        k_base_pre={10: torch.zeros(64), 11: torch.zeros(64)},
        U_k_post={10: u_k, 11: u_k},
        k_base_post={10: torch.zeros(64), 11: torch.zeros(64)},
        U_v={10: u_v, 11: u_v},
        v_base={10: torch.zeros(64), 11: torch.zeros(64)},
    )

    orth = build_orthogonal_subspace(spec, seed=42)
    for l in spec.layers:
        assert float((spec.U_k_pre[l].T @ orth.U_k_pre[l]).abs().max().item()) < 1e-5
        assert float((orth.U_k_pre[l].T @ orth.U_k_pre[l] - torch.eye(4)).abs().max().item()) < 1e-5
        assert float((spec.U_v[l].T @ orth.U_v[l]).abs().max().item()) < 1e-5

    cov_rand = build_covariance_matched_random_subspace(spec, seed=42)
    for l in spec.layers:
        assert float((cov_rand.U_k_pre[l].T @ cov_rand.U_k_pre[l] - torch.eye(4)).abs().max().item()) < 1e-5

    dk = torch.randn((2, 4, 8, 32), generator=gen, dtype=torch.float32)
    dv = torch.randn((2, 4, 8, 32), generator=gen, dtype=torch.float32)
    rk, rv = build_norm_matched_random_kv_perturbation(dk, dv, seed=77)
    assert abs(float(rk.norm(p="fro") - dk.norm(p="fro"))) < 1e-4
    assert abs(float(rv.norm(p="fro") - dv.norm(p="fro"))) < 1e-4

    mismatched = build_layer_mismatched_layers(num_layers=28, target_layers=list(range(18, 28)))
    assert len(mismatched) == 10
    assert set(mismatched).isdisjoint(set(range(18, 28)))

    # Strict zero-overlap guard when k > num_layers / 2 (e.g. Top-Tail [9..27] on 28L)
    with pytest.raises(ValueError, match="strictly disjoint"):
        build_layer_mismatched_layers(num_layers=28, target_layers=list(range(9, 28)))

    # Deranged zero-overlap layer-mismatched subspace control on Top-Tail (28L & 32L)
    for num_l, l0 in ((28, 9), (32, 10)):
        top_tail = list(range(l0, num_l))
        u_k_map = {l: _rand_orthonormal((64, 4), gen) for l in range(num_l)}
        u_v_map = {l: _rand_orthonormal((64, 4), gen) for l in range(num_l)}
        full_spec = KVSubspaceSpec(
            layers=list(range(num_l)),
            rank=4,
            mode="joint",
            num_kv_heads=2,
            head_dim=32,
            U_k_pre=u_k_map,
            k_base_pre={l: torch.randn(64, generator=gen) for l in range(num_l)},
            U_k_post=u_k_map,
            k_base_post={l: torch.zeros(64) for l in range(num_l)},
            U_v=u_v_map,
            v_base={l: torch.randn(64, generator=gen) for l in range(num_l)},
        )
        mis_spec, perm = build_layer_mismatched_subspace(full_spec, target_layers=top_tail)
        assert mis_spec.layers == top_tail
        assert set(perm.keys()) == set(top_tail)
        assert set(perm.values()) == set(top_tail)
        # ZERO same-layer matches and cyclic half-shift distance >= floor(m / 2)
        assert all(dst != src for dst, src in perm.items())
        for i, l in enumerate(top_tail):
            src = perm[l]
            j = top_tail.index(src)
            cyc_dist = min((j - i) % len(top_tail), (i - j) % len(top_tail))
            assert cyc_dist >= len(top_tail) // 2
            assert torch.equal(mis_spec.U_k_pre[l], full_spec.U_k_pre[src])
            assert torch.equal(mis_spec.U_v[l], full_spec.U_v[src])
