"""Memory-bounded detached single-layer KV VJP norms (G_K, G_V, G_VJP) and quantization-safe FD gains (Gamma_FD)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from degauss.hysteresis import score_multi_token_magnetization
from degauss.kv_degauss import KVSubspaceSpec
from degauss.models import (
    LoadedModel,
    cache_num_layers,
    clone_dynamic_cache,
    forward_with_cache,
    get_layer_kv,
    set_layer_kv,
)
from degauss.rope_utils import apply_rope_fp32, compute_position_ids, get_rope_cos_sin


def _expand_subspace_direction(
    u_dir: torch.Tensor,
    target_shape: tuple[int, int, int, int],
    mode: str,
    device: torch.device,
) -> torch.Tensor:
    """Broadcast a top singular vector to `(B, H_kv, S_hist, D)` in fp32."""
    bsz, n_heads, seq_len, head_dim = target_shape
    if mode == "joint":
        vec = u_dir.to(device=device, dtype=torch.float32).reshape(n_heads, head_dim)
    else:
        vec = u_dir.to(device=device, dtype=torch.float32)  # (H_kv, D)
    return vec[None, :, None, :].expand(bsz, n_heads, seq_len, head_dim).contiguous()


def _select_quantization_safe_fd_perturbation(
    k_orig: torch.Tensor,
    v_orig: torch.Tensor,
    u_k_f: torch.Tensor,
    u_v_f: torch.Tensor,
    base_eps: float,
    *,
    min_norm_ratio: float = 0.90,
    min_cosine: float = 0.95,
    max_doublings: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float, float]:
    """Construct `(k_plus, v_plus, k_minus, v_minus)` in `k_orig.dtype` free from bfloat16/fp16 underflow.

    Scales `eps` automatically using the inverse participation ratio (`1 / sqrt(sum(u^4))`,
    which equals `sqrt(S_hist * H_kv * D)` for dense broadcast directions and `sqrt(K_eff)` for
    localized gradients) times `dtype_eps * kv_rms`, then verifies realized step norm ratio >= 0.90
    and realized directional cosine >= 0.95 in `k_orig.dtype`.
    """
    k_f = k_orig.to(dtype=torch.float32)
    v_f = v_orig.to(dtype=torch.float32)

    u_norm = math.hypot(float(u_k_f.norm(p="fro").item()), float(u_v_f.norm(p="fro").item()))
    if u_norm <= 1e-12:
        return k_orig, v_orig, k_orig, v_orig, float(base_eps), 1.0, 1.0

    uk = u_k_f / u_norm
    uv = u_v_f / u_norm

    dtype_eps = float(torch.finfo(k_orig.dtype).eps) if k_orig.is_floating_point() else 1e-7
    eps_eff = float(base_eps)
    if dtype_eps > 1e-5:
        # Low-precision (bfloat16 / float16): scale step to survive ULP rounding
        k_rms = float(k_f.square().mean().sqrt().item())
        v_rms = float(v_f.square().mean().sqrt().item())
        kv_rms = max(k_rms, v_rms, 1e-3)
        u4_sum = float(uk.square().square().sum().item() + uv.square().square().sum().item())
        u_eff_entry = math.sqrt(max(u4_sum, 1e-24))
        # Target per-active-entry step >= 4 * dtype_eps * kv_rms (ensures >95% cosine & >90% norm)
        eps_floor = (4.0 * dtype_eps * kv_rms) / u_eff_entry
        eps_eff = max(eps_eff, eps_floor)

    norm_ratio = 0.0
    cosine = 0.0
    k_plus = k_orig
    v_plus = v_orig
    k_minus = k_orig
    v_minus = v_orig

    for _ in range(max_doublings + 1):
        k_plus = (k_f + eps_eff * uk).to(dtype=k_orig.dtype)
        v_plus = (v_f + eps_eff * uv).to(dtype=v_orig.dtype)
        k_minus = (k_f - eps_eff * uk).to(dtype=k_orig.dtype)
        v_minus = (v_f - eps_eff * uv).to(dtype=v_orig.dtype)

        dk_real = 0.5 * (k_plus.to(dtype=torch.float32) - k_minus.to(dtype=torch.float32))
        dv_real = 0.5 * (v_plus.to(dtype=torch.float32) - v_minus.to(dtype=torch.float32))
        real_norm = math.hypot(float(dk_real.norm(p="fro").item()), float(dv_real.norm(p="fro").item()))
        dot_real = float((dk_real * uk).sum().item() + (dv_real * uv).sum().item())
        norm_ratio = real_norm / max(eps_eff, 1e-12)
        cosine = dot_real / max(real_norm, 1e-12)
        if norm_ratio >= min_norm_ratio and cosine >= min_cosine:
            break
        eps_eff *= 2.0

    if norm_ratio < min_norm_ratio or cosine < min_cosine:
        raise RuntimeError(
            f"FD perturbation underflow in {k_orig.dtype}: norm_ratio={norm_ratio:.4f} (<{min_norm_ratio}), "
            f"cosine={cosine:.4f} (<{min_cosine}) even after scaling eps={eps_eff:.4g}."
        )

    return k_plus, v_plus, k_minus, v_minus, eps_eff, norm_ratio, cosine


def _eval_directional_fd(
    loaded: LoadedModel,
    base_cache: Any,
    layer_idx: int,
    k_orig: torch.Tensor,
    v_orig: torch.Tensor,
    u_k_f: torch.Tensor,
    u_v_f: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    full_pos: torch.Tensor,
    pos_conts: Sequence[str],
    neg_conts: Sequence[str],
    temperature: float,
    base_eps: float,
) -> tuple[float, float, float, float]:
    """Evaluate central finite-difference directional derivative along unit `(u_k_f, u_v_f)`."""
    u_norm = math.hypot(float(u_k_f.norm(p="fro").item()), float(u_v_f.norm(p="fro").item()))
    if u_norm <= 1e-12:
        return 0.0, float(base_eps), 1.0, 1.0

    k_plus, v_plus, k_minus, v_minus, eps_eff, norm_ratio, cosine = _select_quantization_safe_fd_perturbation(
        k_orig, v_orig, u_k_f, u_v_f, base_eps=base_eps
    )
    cache_plus = clone_dynamic_cache(base_cache)
    set_layer_kv(cache_plus, layer_idx, k_plus, v_plus)
    m_plus, _ = score_multi_token_magnetization(
        loaded,
        prefix_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=cache_plus,
        pos_conts=pos_conts,
        neg_conts=neg_conts,
        temperature=temperature,
        position_ids=full_pos,
    )

    cache_minus = clone_dynamic_cache(base_cache)
    set_layer_kv(cache_minus, layer_idx, k_minus, v_minus)
    m_minus, _ = score_multi_token_magnetization(
        loaded,
        prefix_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=cache_minus,
        pos_conts=pos_conts,
        neg_conts=neg_conts,
        temperature=temperature,
        position_ids=full_pos,
    )

    # Divide by realized perturbation projection (2 * eps_eff * norm_ratio * cosine) for exactness
    denom = 2.0 * eps_eff * max(norm_ratio * cosine, 1e-6)
    gamma_fd = float(((m_plus.mean() - m_minus.mean()) / denom).item())
    del cache_plus, cache_minus, m_plus, m_minus
    return gamma_fd, eps_eff, norm_ratio, cosine


def compute_layerwise_kv_vjp_and_fd(
    loaded: LoadedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pos_conts: Sequence[str],
    neg_conts: Sequence[str],
    subspace: KVSubspaceSpec | None = None,
    eps: float = 1e-2,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compute detached single-layer KV VJP norms (G_K, G_V, G_VJP) and quantization-safe FD gains.

    Computes BOTH:
      1. Gradient-aligned FD (`Gamma_FD_grad`) vs `G_VJP` (linear-regime autograd sanity check);
      2. When `subspace` is supplied, subspace-directional FD (`Gamma_FD_subspace`) vs exact
         projected directional VJP `G_VJP_subspace = <grad_{K,V} M, u_subspace>` (and its abs).

    Detaches historical KV tensors per layer (`K_hist.detach().requires_grad_(True)`) so autograd
    never performs full-graph BPTT through history, keeping peak VRAM bounded (<35 GB on 14B).
    """
    bsz, seq_len = input_ids.shape
    if seq_len < 2:
        raise ValueError(f"Expected sequence length >= 2 for historical KV sensitivity, got {seq_len}")

    hist_ids = input_ids[:, :-1]
    hist_mask = attention_mask[:, :-1]
    hist_pos = compute_position_ids(hist_mask, past_len=0)
    full_pos = compute_position_ids(attention_mask, past_len=0)

    with torch.no_grad():
        hist_out = forward_with_cache(
            loaded,
            input_ids=hist_ids,
            attention_mask=hist_mask,
            position_ids=hist_pos,
            use_cache=True,
            logits_to_keep=1,
        )
        base_cache = hist_out.past_key_values
        n_layers = cache_num_layers(base_cache)
        cos_hist, sin_hist = (
            get_rope_cos_sin(loaded, hist_pos, head_dim=loaded.spec.head_dim, dtype=torch.float32)
            if subspace is not None
            else (None, None)
        )

    g_k_list: list[float] = []
    g_v_list: list[float] = []
    g_vjp_list: list[float] = []
    gamma_fd_grad_list: list[float] = []
    gamma_fd_sub_list: list[float] = []
    g_vjp_sub_list: list[float] = []
    g_vjp_sub_abs_list: list[float] = []

    norm_ratios_grad: list[float] = []
    cosines_grad: list[float] = []
    eps_grad_list: list[float] = []
    norm_ratios_sub: list[float] = []
    cosines_sub: list[float] = []
    eps_sub_list: list[float] = []

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 999.0
    )
    low_vram = torch.cuda.is_available() and (vram_gb < 28.0 or loaded.spec.kv_dim >= 2048)
    vjp_cont_batch = 2 if low_vram else None

    for l in range(n_layers):
        # 1. Detached single-layer leaf VJP
        vjp_cache = clone_dynamic_cache(base_cache)
        k_orig, v_orig = get_layer_kv(vjp_cache, l)
        k_leaf = k_orig.detach().clone().requires_grad_(True)
        v_leaf = v_orig.detach().clone().requires_grad_(True)
        set_layer_kv(vjp_cache, l, k_leaf, v_leaf)

        m_logit, _ = score_multi_token_magnetization(
            loaded,
            prefix_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=vjp_cache,
            pos_conts=pos_conts,
            neg_conts=neg_conts,
            temperature=temperature,
            position_ids=full_pos,
            enable_grad=True,
            cont_batch_size=vjp_cont_batch,
        )
        grad_k, grad_v = torch.autograd.grad(
            m_logit.mean(),
            (k_leaf, v_leaf),
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        gk_t = torch.zeros_like(k_leaf, dtype=torch.float32) if grad_k is None else grad_k.detach().to(dtype=torch.float32)
        gv_t = torch.zeros_like(v_leaf, dtype=torch.float32) if grad_v is None else grad_v.detach().to(dtype=torch.float32)

        gk_norm = float(gk_t.norm(p="fro").item())
        gv_norm = float(gv_t.norm(p="fro").item())
        gvjp_norm = float(math.hypot(gk_norm, gv_norm))
        g_k_list.append(gk_norm)
        g_v_list.append(gv_norm)
        g_vjp_list.append(gvjp_norm)
        del vjp_cache, k_leaf, v_leaf, m_logit, grad_k, grad_v
        if low_vram:
            torch.cuda.empty_cache()

        # 2. Gradient-aligned FD sanity check (Gamma_FD_grad vs G_VJP)
        with torch.no_grad():
            gfd_grad, eps_g, nr_g, cos_g = _eval_directional_fd(
                loaded,
                base_cache,
                l,
                k_orig,
                v_orig,
                gk_t,
                gv_t,
                input_ids=input_ids,
                attention_mask=attention_mask,
                full_pos=full_pos,
                pos_conts=pos_conts,
                neg_conts=neg_conts,
                temperature=temperature,
                base_eps=eps,
            )
            gamma_fd_grad_list.append(gfd_grad)
            eps_grad_list.append(eps_g)
            norm_ratios_grad.append(nr_g)
            cosines_grad.append(cos_g)

            # 3. Subspace-directional FD vs exact projected directional VJP
            if subspace is not None and l in subspace.U_k_pre and cos_hist is not None and sin_hist is not None:
                u_k_pre_dir = _expand_subspace_direction(
                    subspace.U_k_pre[l][..., 0],
                    tuple(k_orig.shape),
                    subspace.mode,
                    k_orig.device,
                )
                u_k_rot = apply_rope_fp32(u_k_pre_dir, cos_hist, sin_hist)
                u_v_dir = _expand_subspace_direction(
                    subspace.U_v[l][..., 0],
                    tuple(v_orig.shape),
                    subspace.mode,
                    v_orig.device,
                )
                joint_norm = math.hypot(
                    float(u_k_rot.norm(p="fro").item()),
                    float(u_v_dir.norm(p="fro").item()),
                )
                if joint_norm > 1e-12:
                    u_k_unit = u_k_rot / joint_norm
                    u_v_unit = u_v_dir / joint_norm
                    g_vjp_sub = float((gk_t * u_k_unit).sum().item() + (gv_t * u_v_unit).sum().item())
                    gfd_sub, eps_s, nr_s, cos_s = _eval_directional_fd(
                        loaded,
                        base_cache,
                        l,
                        k_orig,
                        v_orig,
                        u_k_unit,
                        u_v_unit,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        full_pos=full_pos,
                        pos_conts=pos_conts,
                        neg_conts=neg_conts,
                        temperature=temperature,
                        base_eps=eps,
                    )
                else:
                    g_vjp_sub, gfd_sub, eps_s, nr_s, cos_s = 0.0, 0.0, float(eps), 1.0, 1.0
                g_vjp_sub_list.append(g_vjp_sub)
                g_vjp_sub_abs_list.append(abs(g_vjp_sub))
                gamma_fd_sub_list.append(gfd_sub)
                eps_sub_list.append(eps_s)
                norm_ratios_sub.append(nr_s)
                cosines_sub.append(cos_s)
            else:
                g_vjp_sub_list.append(gvjp_norm)
                g_vjp_sub_abs_list.append(gvjp_norm)
                gamma_fd_sub_list.append(gfd_grad)
                eps_sub_list.append(eps_g)
                norm_ratios_sub.append(nr_g)
                cosines_sub.append(cos_g)

            del gk_t, gv_t
            if low_vram:
                torch.cuda.empty_cache()

    has_subspace = subspace is not None
    all_nr = norm_ratios_grad + (norm_ratios_sub if has_subspace else [])
    all_cos = cosines_grad + (cosines_sub if has_subspace else [])

    return {
        "layers": [float(l) for l in range(n_layers)],
        "G_K": g_k_list,
        "G_V": g_v_list,
        "G_VJP": g_vjp_list,
        "Gamma_FD": gamma_fd_sub_list if has_subspace else gamma_fd_grad_list,
        "Gamma_FD_grad": gamma_fd_grad_list,
        "Gamma_FD_subspace": gamma_fd_sub_list,
        "G_VJP_subspace": g_vjp_sub_list,
        "G_VJP_subspace_abs": g_vjp_sub_abs_list,
        "fd_diagnostics": {
            "min_norm_ratio": float(min(all_nr)) if all_nr else 1.0,
            "min_cosine": float(min(all_cos)) if all_cos else 1.0,
            "mean_eps_grad": float(sum(eps_grad_list) / len(eps_grad_list)) if eps_grad_list else float(eps),
            "mean_eps_subspace": float(sum(eps_sub_list) / len(eps_sub_list)) if eps_sub_list else float(eps),
            "dtype": str(get_layer_kv(base_cache, 0)[0].dtype) if n_layers > 0 else "unknown",
        },
    }
