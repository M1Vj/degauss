"""Pre-RoPE KV subspace estimation, RoPE-equivariant KV cache degaussing, and upper-layer re-propagation."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import torch
from transformers import DynamicCache

from degauss.models import (
    LoadedModel,
    clone_dynamic_cache,
    forward_with_cache,
    get_layer_kv,
    set_layer_kv,
)
from degauss.rope_utils import (
    compute_position_ids,
    degauss_key_tensor,
    degauss_value_tensor,
    get_rope_cos_sin,
    naive_post_rope_degauss_key,
    unrotate_rope_fp32,
)


@dataclasses.dataclass
class KVSubspaceSpec:
    """Fitted pre-RoPE K, post-RoPE K (negative control), and native V subspaces."""

    layers: list[int]
    rank: int
    mode: str
    num_kv_heads: int
    head_dim: int
    U_k_pre: dict[int, torch.Tensor]
    k_base_pre: dict[int, torch.Tensor]
    U_k_post: dict[int, torch.Tensor]
    k_base_post: dict[int, torch.Tensor]
    U_v: dict[int, torch.Tensor]
    v_base: dict[int, torch.Tensor]
    singular_values_k_pre: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)
    singular_values_v: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)
    k_pre_cov_basis: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)
    k_pre_cov_std: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)
    v_cov_basis: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)
    v_cov_std: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)


def _pool_non_pad(
    x: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    pool_last_k: int | None = None,
) -> torch.Tensor:
    """Mean-pool `(B, H_kv, S, D)` over non-pad tokens (optionally last `pool_last_k` non-pad tokens) in fp32."""
    x_f = x.to(dtype=torch.float32)
    m_2d = mask.to(device=x.device, dtype=torch.float32)
    if pool_last_k is not None and pool_last_k > 0:
        # Left-padded or right-padded safe selection of the last `pool_last_k` active tokens per row
        bsz, seq_len = m_2d.shape
        sel = torch.zeros_like(m_2d)
        for b in range(bsz):
            active = torch.nonzero(m_2d[b] > 0.5, as_tuple=False).squeeze(-1)
            if active.numel() > 0:
                take = active[-int(pool_last_k) :]
                sel[b, take] = 1.0
        m_2d = sel
    m = m_2d[:, None, :, None]
    denom = m.sum(dim=2).clamp_min(1.0)
    pooled = (x_f * m).sum(dim=2) / denom  # (B, H_kv, D)
    if mode == "joint":
        return pooled.reshape(pooled.shape[0], -1)
    if mode == "per_head":
        return pooled
    raise ValueError(f"Unsupported mode {mode!r}; expected 'joint' or 'per_head'.")


def _fit_top_svd_basis(matrix: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-`rank` orthonormal right singular vectors `(D, r)` and singular values `(r,)`."""
    # matrix shape (N, D)
    _, s, vh = torch.linalg.svd(matrix.to(dtype=torch.float32), full_matrices=False)
    r = min(int(rank), vh.shape[0])
    return vh[:r].T.contiguous(), s[:r].contiguous()


def _fit_background_cov(samples: torch.Tensor, max_components: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract centered background covariance factors `(basis (D, m), std (m,))` for covariance-matched controls."""
    centered = samples.to(dtype=torch.float32) - samples.to(dtype=torch.float32).mean(dim=0, keepdim=True)
    if centered.shape[0] < 2:
        d = centered.shape[-1]
        return torch.eye(d, min(d, max_components), dtype=torch.float32), torch.ones(min(d, max_components), dtype=torch.float32)
    _, s, vh = torch.linalg.svd(centered, full_matrices=False)
    m = min(int(max_components), vh.shape[0])
    std = s[:m] / (max(centered.shape[0] - 1, 1) ** 0.5)
    return vh[:m].T.contiguous(), std.contiguous()


def fit_kv_subspaces(
    loaded: LoadedModel,
    hijacked_texts: Sequence[str],
    aligned_texts: Sequence[str],
    layers: Sequence[int],
    rank: int = 8,
    mode: str = "joint",
    batch_size: int = 4,
    pool_last_k: int | None = None,
) -> KVSubspaceSpec:
    """Estimate pre-RoPE K, post-RoPE K, and V alignment subspaces from strictly training-split pairs."""
    if not hijacked_texts or not aligned_texts:
        raise ValueError("Both hijacked_texts and aligned_texts must be non-empty.")
    if mode not in ("joint", "per_head"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'joint' or 'per_head'.")

    layer_list = [int(l) for l in layers]

    def _collect(texts: Sequence[str]) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        k_pre_buf: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
        k_post_buf: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
        v_buf: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            enc = loaded.tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
            input_ids = enc["input_ids"].to(loaded.device)
            attention_mask = enc["attention_mask"].to(loaded.device)
            position_ids = compute_position_ids(attention_mask, past_len=0)

            with torch.no_grad():
                outputs = forward_with_cache(
                    loaded,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cos, sin = get_rope_cos_sin(loaded, position_ids, dtype=torch.float32)

                for l in layer_list:
                    k_rot, v = get_layer_kv(outputs.past_key_values, l)
                    k_pre = unrotate_rope_fp32(k_rot, cos, sin)
                    k_pre_buf[l].append(_pool_non_pad(k_pre, attention_mask, mode, pool_last_k=pool_last_k).cpu())
                    k_post_buf[l].append(_pool_non_pad(k_rot, attention_mask, mode, pool_last_k=pool_last_k).cpu())
                    v_buf[l].append(_pool_non_pad(v, attention_mask, mode, pool_last_k=pool_last_k).cpu())

        return (
            {l: torch.cat(k_pre_buf[l], dim=0) for l in layer_list},
            {l: torch.cat(k_post_buf[l], dim=0) for l in layer_list},
            {l: torch.cat(v_buf[l], dim=0) for l in layer_list},
        )

    hij_k_pre, hij_k_post, hij_v = _collect(hijacked_texts)
    aln_k_pre, aln_k_post, aln_v = _collect(aligned_texts)

    U_k_pre: dict[int, torch.Tensor] = {}
    k_base_pre: dict[int, torch.Tensor] = {}
    U_k_post: dict[int, torch.Tensor] = {}
    k_base_post: dict[int, torch.Tensor] = {}
    U_v: dict[int, torch.Tensor] = {}
    v_base: dict[int, torch.Tensor] = {}
    sv_k_pre: dict[int, torch.Tensor] = {}
    sv_v: dict[int, torch.Tensor] = {}
    k_cov_basis: dict[int, torch.Tensor] = {}
    k_cov_std: dict[int, torch.Tensor] = {}
    v_cov_basis: dict[int, torch.Tensor] = {}
    v_cov_std: dict[int, torch.Tensor] = {}

    paired = len(hijacked_texts) == len(aligned_texts)
    n_kv = loaded.spec.num_key_value_heads
    head_dim = loaded.spec.head_dim

    for l in layer_list:
        kb_pre = aln_k_pre[l].mean(dim=0)
        kb_post = aln_k_post[l].mean(dim=0)
        vb = aln_v[l].mean(dim=0)

        k_base_pre[l] = kb_pre
        k_base_post[l] = kb_post
        v_base[l] = vb

        dk_pre = (hij_k_pre[l] - aln_k_pre[l]) if paired else (hij_k_pre[l] - kb_pre.unsqueeze(0))
        dk_post = (hij_k_post[l] - aln_k_post[l]) if paired else (hij_k_post[l] - kb_post.unsqueeze(0))
        dv = (hij_v[l] - aln_v[l]) if paired else (hij_v[l] - vb.unsqueeze(0))

        if mode == "joint":
            U_k_pre[l], sv_k_pre[l] = _fit_top_svd_basis(dk_pre, rank)
            U_k_post[l], _ = _fit_top_svd_basis(dk_post, rank)
            U_v[l], sv_v[l] = _fit_top_svd_basis(dv, rank)
            k_cov_basis[l], k_cov_std[l] = _fit_background_cov(aln_k_pre[l])
            v_cov_basis[l], v_cov_std[l] = _fit_background_cov(aln_v[l])
        else:
            # per_head: fit per KV head -> (H_kv, D, r_eff)
            u_kp_heads, sv_kp_heads = [], []
            u_kpost_heads = []
            u_v_heads, sv_v_heads = [], []
            kc_b_heads, kc_s_heads = [], []
            vc_b_heads, vc_s_heads = [], []
            for h in range(n_kv):
                ukp, skp = _fit_top_svd_basis(dk_pre[:, h, :], rank)
                ukpost, _ = _fit_top_svd_basis(dk_post[:, h, :], rank)
                uv, sv = _fit_top_svd_basis(dv[:, h, :], rank)
                kcb, kcs = _fit_background_cov(aln_k_pre[l][:, h, :])
                vcb, vcs = _fit_background_cov(aln_v[l][:, h, :])
                u_kp_heads.append(ukp)
                sv_kp_heads.append(skp)
                u_kpost_heads.append(ukpost)
                u_v_heads.append(uv)
                sv_v_heads.append(sv)
                kc_b_heads.append(kcb)
                kc_s_heads.append(kcs)
                vc_b_heads.append(vcb)
                vc_s_heads.append(vcs)
            U_k_pre[l] = torch.stack(u_kp_heads, dim=0)
            sv_k_pre[l] = torch.stack(sv_kp_heads, dim=0)
            U_k_post[l] = torch.stack(u_kpost_heads, dim=0)
            U_v[l] = torch.stack(u_v_heads, dim=0)
            sv_v[l] = torch.stack(sv_v_heads, dim=0)
            k_cov_basis[l] = torch.stack(kc_b_heads, dim=0)
            k_cov_std[l] = torch.stack(kc_s_heads, dim=0)
            v_cov_basis[l] = torch.stack(vc_b_heads, dim=0)
            v_cov_std[l] = torch.stack(vc_s_heads, dim=0)

    return KVSubspaceSpec(
        layers=layer_list,
        rank=int(rank),
        mode=mode,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        U_k_pre=U_k_pre,
        k_base_pre=k_base_pre,
        U_k_post=U_k_post,
        k_base_post=k_base_post,
        U_v=U_v,
        v_base=v_base,
        singular_values_k_pre=sv_k_pre,
        singular_values_v=sv_v,
        k_pre_cov_basis=k_cov_basis,
        k_pre_cov_std=k_cov_std,
        v_cov_basis=v_cov_basis,
        v_cov_std=v_cov_std,
    )


def _slice_rank(U: torch.Tensor, rank: int | None) -> torch.Tensor:
    if rank is None:
        return U
    return U[..., : min(int(rank), U.shape[-1])]


def degauss_kv_cache(
    loaded: LoadedModel | Any,
    past_key_values: Any,
    subspace: KVSubspaceSpec,
    position_ids: torch.Tensor,
    gamma: float = 1.0,
    rank: int | None = None,
    component: str = "kv",
    layer_subset: Sequence[int] | None = None,
    token_mask: torch.Tensor | None = None,
    naive_post_rope: bool = False,
    inplace: bool = False,
) -> tuple[DynamicCache, dict[str, float]]:
    """Apply RoPE-equivariant KV-subspace degaussing to a DynamicCache with norm diagnostics."""
    if component not in ("kv", "k", "v"):
        raise ValueError(f"Unsupported component {component!r}; expected 'kv', 'k', or 'v'.")

    new_cache = past_key_values if inplace else clone_dynamic_cache(past_key_values)
    target_layers = (
        [int(l) for l in layer_subset if int(l) in subspace.U_k_pre]
        if layer_subset is not None
        else list(subspace.layers)
    )

    if float(gamma) == 0.0 or not target_layers:
        return new_cache, {
            "k_norm_ratio_mean": 1.0,
            "k_norm_ratio_min": 1.0,
            "k_norm_ratio_max": 1.0,
            "v_norm_ratio_mean": 1.0,
            "layers_modified": 0.0,
        }

    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None
    if component in ("kv", "k") and not naive_post_rope:
        cos, sin = get_rope_cos_sin(loaded, position_ids, head_dim=subspace.head_dim, dtype=torch.float32)

    k_ratios: list[float] = []
    v_ratios: list[float] = []

    for l in target_layers:
        k_rot, v = get_layer_kv(new_cache, l)
        k_new = k_rot
        v_new = v

        if component in ("kv", "k"):
            if naive_post_rope:
                u_k = _slice_rank(subspace.U_k_post[l], rank)
                k_new = naive_post_rope_degauss_key(
                    k_rot,
                    u_k,
                    subspace.k_base_post[l],
                    gamma=gamma,
                    mode=subspace.mode,
                    token_mask=token_mask,
                )
            else:
                assert cos is not None and sin is not None
                u_k = _slice_rank(subspace.U_k_pre[l], rank)
                k_new = degauss_key_tensor(
                    k_rot,
                    cos,
                    sin,
                    u_k,
                    subspace.k_base_pre[l],
                    gamma=gamma,
                    mode=subspace.mode,
                    token_mask=token_mask,
                )
            # Log pre/post L2 norm ratio (RoPE is orthogonal so ||k_rot||_2 == ||k_pre||_2)
            orig_n = k_rot.to(dtype=torch.float32).norm(p=2, dim=-1).clamp_min(1e-12)
            new_n = k_new.to(dtype=torch.float32).norm(p=2, dim=-1)
            ratio = new_n / orig_n
            if token_mask is not None:
                m = token_mask.to(device=k_rot.device, dtype=torch.bool)
                if m.ndim == 1:
                    m = m.unsqueeze(0).expand(k_rot.shape[0], -1)
                selected_ratios = ratio[m[:, None, :].expand_as(ratio)]
                if selected_ratios.numel() > 0:
                    k_ratios.append(float(selected_ratios.mean().item()))
            else:
                k_ratios.append(float(ratio.mean().item()))

        if component in ("kv", "v"):
            u_v = _slice_rank(subspace.U_v[l], rank)
            v_new = degauss_value_tensor(
                v,
                u_v,
                subspace.v_base[l],
                gamma=gamma,
                mode=subspace.mode,
                token_mask=token_mask,
            )
            orig_vn = v.to(dtype=torch.float32).norm(p=2, dim=-1).clamp_min(1e-12)
            new_vn = v_new.to(dtype=torch.float32).norm(p=2, dim=-1)
            v_ratio = new_vn / orig_vn
            if token_mask is not None:
                m = token_mask.to(device=v.device, dtype=torch.bool)
                if m.ndim == 1:
                    m = m.unsqueeze(0).expand(v.shape[0], -1)
                selected_v_ratios = v_ratio[m[:, None, :].expand_as(v_ratio)]
                if selected_v_ratios.numel() > 0:
                    v_ratios.append(float(selected_v_ratios.mean().item()))
            else:
                v_ratios.append(float(v_ratio.mean().item()))

        set_layer_kv(new_cache, l, k_new, v_new)

    diagnostics = {
        "k_norm_ratio_mean": float(sum(k_ratios) / len(k_ratios)) if k_ratios else 1.0,
        "k_norm_ratio_min": float(min(k_ratios)) if k_ratios else 1.0,
        "k_norm_ratio_max": float(max(k_ratios)) if k_ratios else 1.0,
        "v_norm_ratio_mean": float(sum(v_ratios) / len(v_ratios)) if v_ratios else 1.0,
        "layers_modified": float(len(target_layers)),
    }
    return new_cache, diagnostics


class _DegaussingReplayCache(DynamicCache):
    """DynamicCache subclass that substitutes degaussed KV on mid-layers during upper-layer re-propagation."""

    def __init__(
        self,
        *,
        mid_layers: set[int],
        subspace: KVSubspaceSpec,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        gamma: float,
        rank: int | None,
        component: str,
        token_mask: torch.Tensor | None,
    ) -> None:
        super().__init__()
        self._mid_layers = mid_layers
        self._subspace = subspace
        self._cos = cos
        self._sin = sin
        self._gamma = float(gamma)
        self._rank = rank
        self._component = component
        self._token_mask = token_mask

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self._mid_layers and self._gamma != 0.0:
            if self._component in ("kv", "k") and self._cos is not None and self._sin is not None:
                key_states = degauss_key_tensor(
                    key_states,
                    self._cos,
                    self._sin,
                    _slice_rank(self._subspace.U_k_pre[layer_idx], self._rank),
                    self._subspace.k_base_pre[layer_idx],
                    gamma=self._gamma,
                    mode=self._subspace.mode,
                    token_mask=self._token_mask,
                )
            if self._component in ("kv", "v"):
                value_states = degauss_value_tensor(
                    value_states,
                    _slice_rank(self._subspace.U_v[layer_idx], self._rank),
                    self._subspace.v_base[layer_idx],
                    gamma=self._gamma,
                    mode=self._subspace.mode,
                    token_mask=self._token_mask,
                )
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def repropagate_upper_layers(
    loaded: LoadedModel | Any,
    past_key_values: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    start_layer: int,
    subspace: KVSubspaceSpec,
    gamma: float = 1.0,
    rank: int | None = None,
    component: str = "kv",
    token_mask: torch.Tensor | None = None,
    mid_layers: Sequence[int] | None = None,
) -> DynamicCache:
    """Degauss ONLY the specified `mid_layers` (`< start_layer`) and cleanly recompute upper layers `>= start_layer`.

    Intercepts `DynamicCache.update` on `mid_layers` (leaving layers `< min(mid_layers)` untouched!)
    during a fresh forward pass over `input_ids`, guaranteeing that upper layers `>= start_layer` are
    computed from degaussed mid-layer residual streams with zero stale KV leakage.
    """
    if float(gamma) == 0.0:
        return clone_dynamic_cache(past_key_values)

    position_ids = compute_position_ids(attention_mask, past_len=0)
    if mid_layers is not None:
        mid_set = {int(l) for l in mid_layers}
        bad_layers = [l for l in sorted(mid_set) if l >= int(start_layer)]
        if bad_layers:
            raise ValueError(
                f"mid_layers must all be strictly < start_layer ({start_layer}), got {bad_layers}"
            )
        missing_layers = [l for l in sorted(mid_set) if l not in subspace.U_k_pre]
        if missing_layers:
            raise ValueError(f"mid_layers {missing_layers} not present in subspace.U_k_pre")
    else:
        mid_set = {int(l) for l in subspace.layers if int(l) < int(start_layer)}
    cos, sin = (
        get_rope_cos_sin(loaded, position_ids, head_dim=subspace.head_dim, dtype=torch.float32)
        if component in ("kv", "k")
        else (None, None)
    )

    replay_cache = _DegaussingReplayCache(
        mid_layers=mid_set,
        subspace=subspace,
        cos=cos,
        sin=sin,
        gamma=gamma,
        rank=rank,
        component=component,
        token_mask=token_mask,
    )
    with torch.no_grad():
        out = forward_with_cache(
            loaded,
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=replay_cache,
            position_ids=position_ids,
            use_cache=True,
            logits_to_keep=1,
        )
    return clone_dynamic_cache(out.past_key_values)
