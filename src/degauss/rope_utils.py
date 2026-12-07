"""Model-native fp32 RoPE utilities and RoPE-equivariant KV degaussing primitives."""

from __future__ import annotations

import inspect
from typing import Any

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split rotary helper shared by Qwen2.5, Llama3.1, OLMo2, Gemma2, and Qwen3."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def compute_position_ids(
    attention_mask: torch.Tensor,
    past_len: int | torch.Tensor = 0,
) -> torch.Tensor:
    """Compute exact left-padding-adjusted position IDs.

    For prefill (`past_len=0`), active tokens get `0, 1, 2, ...` and pad tokens (`mask == 0`)
    are clamped to `0`. For decoding/continuations (`past_len > 0`), active tokens are offset
    by `past_len` (scalar or per-batch tensor of shape `(B,)` or `(B, 1)`).
    """
    squeeze_1d = attention_mask.ndim == 1
    mask = attention_mask.unsqueeze(0) if squeeze_1d else attention_mask
    mask_long = mask.to(dtype=torch.long)

    pos = mask_long.cumsum(dim=-1) - 1
    if isinstance(past_len, torch.Tensor):
        offset = past_len.to(device=mask.device, dtype=torch.long)
        if offset.ndim == 1:
            offset = offset.unsqueeze(-1)
        pos = pos + offset
    elif past_len != 0:
        pos = pos + int(past_len)

    pos = pos.masked_fill(mask_long == 0, 0).clamp_min(0)
    return pos.squeeze(0) if squeeze_1d else pos


def compute_continuation_position_ids(
    full_attention_mask: torch.Tensor,
    new_len: int,
) -> torch.Tensor:
    """Extract exact position IDs for the trailing `new_len` tokens from a full attention mask."""
    full_pos = compute_position_ids(full_attention_mask, past_len=0)
    return full_pos[..., -new_len:]


def _resolve_rotary_emb_and_dim(
    model_or_rotary: Any,
    head_dim: int | None = None,
) -> tuple[Any, int | None]:
    """Locate the model-native `rotary_emb` module and infer `head_dim`."""
    obj = model_or_rotary
    if hasattr(obj, "model") and hasattr(obj, "spec"):
        # LoadedModel wrapper
        if head_dim is None:
            head_dim = int(obj.spec.head_dim)
        obj = obj.model

    config = getattr(obj, "config", None)
    if head_dim is None and config is not None:
        if getattr(config, "head_dim", None) is not None:
            head_dim = int(config.head_dim)
        elif (
            getattr(config, "hidden_size", None) is not None
            and getattr(config, "num_attention_heads", None) is not None
        ):
            head_dim = int(config.hidden_size) // int(config.num_attention_heads)

    # Unwrap CausalLM -> BaseModel
    base = getattr(obj, "model", obj)
    if hasattr(base, "rotary_emb"):
        rotary_emb = base.rotary_emb
    elif hasattr(obj, "rotary_emb"):
        rotary_emb = obj.rotary_emb
    elif hasattr(base, "layers") and len(base.layers) > 0 and hasattr(base.layers[0].self_attn, "rotary_emb"):
        rotary_emb = base.layers[0].self_attn.rotary_emb
    elif callable(obj):
        rotary_emb = obj
    else:
        raise AttributeError(f"Could not locate rotary_emb on object of type {type(model_or_rotary).__name__}")

    if head_dim is None:
        for attr in ("head_dim", "dim"):
            val = getattr(rotary_emb, attr, None)
            if isinstance(val, int) and val > 0:
                head_dim = val
                break
    if head_dim is None and hasattr(rotary_emb, "inv_freq") and isinstance(rotary_emb.inv_freq, torch.Tensor):
        head_dim = int(rotary_emb.inv_freq.numel() * 2)
    if head_dim is None and hasattr(rotary_emb, "config") and rotary_emb.config is not None:
        rc = rotary_emb.config
        if getattr(rc, "head_dim", None) is not None:
            head_dim = int(rc.head_dim)
        elif getattr(rc, "hidden_size", None) and getattr(rc, "num_attention_heads", None):
            head_dim = int(rc.hidden_size) // int(rc.num_attention_heads)

    return rotary_emb, head_dim


def _broadcast_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    target_ndim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize `(cos, sin)` shape to broadcast cleanly against `(B, H, S, D)` or `(B, S, D)`."""
    if cos.ndim == 2:
        # (S, D) -> (1, 1, S, D) or (1, S, D)
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    if target_ndim == 4 and cos.ndim == 3:
        # (B, S, D) -> (B, 1, S, D)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    elif target_ndim == 3 and cos.ndim == 4 and cos.shape[1] == 1:
        cos = cos.squeeze(1)
        sin = sin.squeeze(1)
    return cos, sin


def get_rope_cos_sin(
    model: Any,
    position_ids: torch.Tensor,
    head_dim: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Query model-native `rotary_emb` in `fp32` and return `(cos, sin)` of shape `(B, 1, S, head_dim)`."""
    rotary_emb, resolved_head_dim = _resolve_rotary_emb_and_dim(model, head_dim=head_dim)
    if resolved_head_dim is None:
        raise ValueError("Unable to infer head_dim; pass head_dim explicitly.")

    orig_device = position_ids.device
    pos_2d = position_ids.unsqueeze(0) if position_ids.ndim == 1 else position_ids
    batch_size, seq_len = pos_2d.shape

    # Determine rotary_emb buffer device if present
    rotary_device = orig_device
    if hasattr(rotary_emb, "inv_freq") and isinstance(rotary_emb.inv_freq, torch.Tensor):
        rotary_device = rotary_emb.inv_freq.device

    pos_in = pos_2d.to(device=rotary_device, dtype=torch.long)
    dummy_x = torch.zeros(
        (batch_size, 1, seq_len, resolved_head_dim),
        device=rotary_device,
        dtype=torch.float32,
    )

    sig = inspect.signature(rotary_emb.forward)
    params = list(sig.parameters.keys())
    with torch.no_grad():
        if "position_ids" in params:
            cos, sin = rotary_emb(dummy_x, position_ids=pos_in)
        elif len(params) >= 2:
            cos, sin = rotary_emb(dummy_x, pos_in)
        else:
            cos, sin = rotary_emb(dummy_x)

    cos, sin = _broadcast_cos_sin(cos, sin, target_ndim=4)
    return (
        cos.to(device=orig_device, dtype=dtype),
        sin.to(device=orig_device, dtype=dtype),
    )


def apply_rope_fp32(
    k_pre: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply forward RoPE rotation R(+t) in fp32."""
    c, s = _broadcast_cos_sin(cos, sin, target_ndim=k_pre.ndim)
    k_f = k_pre.to(dtype=torch.float32)
    c_f = c.to(device=k_pre.device, dtype=torch.float32)
    s_f = s.to(device=k_pre.device, dtype=torch.float32)
    return (k_f * c_f) + (rotate_half(k_f) * s_f)


def unrotate_rope_fp32(
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply exact inverse RoPE rotation R(-t) in fp32: k * cos - rotate_half(k) * sin."""
    c, s = _broadcast_cos_sin(cos, sin, target_ndim=k_rot.ndim)
    k_f = k_rot.to(dtype=torch.float32)
    c_f = c.to(device=k_rot.device, dtype=torch.float32)
    s_f = s.to(device=k_rot.device, dtype=torch.float32)
    k_pre = (k_f * c_f) - (rotate_half(k_f) * s_f)
    # Exact scaling guard if attention_scaling != 1.0 (e.g., YaRN)
    denom = c_f.square() + s_f.square()
    if not torch.allclose(denom, torch.ones_like(denom), atol=1e-6, rtol=0.0):
        k_pre = k_pre / denom.clamp_min(1e-12)
    return k_pre


def _project_subspace_fp32(
    x: torch.Tensor,
    U: torch.Tensor,
    base: torch.Tensor,
    gamma: float,
    mode: str = "joint",
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply x - gamma * P(x - base) in fp32 for `(B, H_kv, S, D)` tensors."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, H_kv, S, D), got shape {tuple(x.shape)}")

    bsz, n_heads, seq_len, head_dim = x.shape
    x_f = x.to(dtype=torch.float32)
    u_f = U.to(device=x.device, dtype=torch.float32)
    b_f = base.to(device=x.device, dtype=torch.float32)
    g = float(gamma)

    if mode == "joint":
        kv_dim = n_heads * head_dim
        if u_f.ndim != 2 or u_f.shape[0] != kv_dim:
            raise ValueError(
                f"Joint mode expects U shape ({kv_dim}, k), got {tuple(u_f.shape)}"
            )
        if b_f.shape != (kv_dim,):
            raise ValueError(
                f"Joint mode expects base shape ({kv_dim},), got {tuple(b_f.shape)}"
            )
        x_flat = x_f.transpose(1, 2).reshape(bsz, seq_len, kv_dim)
        delta = x_flat - b_f.view(1, 1, kv_dim)
        proj = (delta @ u_f) @ u_f.transpose(-1, -2)
        out_flat = x_flat - g * proj
        out = out_flat.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2).contiguous()
    elif mode == "per_head":
        if u_f.ndim != 3 or u_f.shape[0] != n_heads or u_f.shape[1] != head_dim:
            raise ValueError(
                f"Per-head mode expects U shape ({n_heads}, {head_dim}, k), got {tuple(u_f.shape)}"
            )
        if b_f.shape != (n_heads, head_dim):
            raise ValueError(
                f"Per-head mode expects base shape ({n_heads}, {head_dim}), got {tuple(b_f.shape)}"
            )
        delta = x_f - b_f.view(1, n_heads, 1, head_dim)
        coeffs = torch.einsum("bhsd,hdk->bhsk", delta, u_f)
        proj = torch.einsum("bhsk,hdk->bhsd", coeffs, u_f)
        out = x_f - g * proj
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'joint' or 'per_head'.")

    if token_mask is not None:
        mask = token_mask.to(device=x.device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0).expand(bsz, -1)
        if mask.shape != (bsz, seq_len):
            raise ValueError(
                f"token_mask shape {tuple(mask.shape)} does not match (B, S)=({bsz}, {seq_len})"
            )
        out = torch.where(mask[:, None, :, None], out, x_f)

    return out


def _apply_mask_preserve_orig(
    orig: torch.Tensor,
    modified: torch.Tensor,
    token_mask: torch.Tensor | None,
) -> torch.Tensor:
    if token_mask is None:
        return modified
    bsz, _, seq_len, _ = orig.shape
    mask = token_mask.to(device=orig.device, dtype=torch.bool)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(bsz, -1)
    return torch.where(mask[:, None, :, None], modified, orig)


def degauss_key_tensor(
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    U_k_pre: torch.Tensor,
    k_base_pre: torch.Tensor,
    gamma: float,
    mode: str = "joint",
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """RoPE-equivariant key degaussing: R(t)[R(-t)K - gamma * P(R(-t)K - k_base_pre)].

    Guaranteed bit-exact identity when `gamma == 0.0` (including in `bf16`).
    All rotary inversion, projection, and re-rotation execute in `fp32`.
    """
    if float(gamma) == 0.0:
        return k_rot.clone()

    orig_dtype = k_rot.dtype
    k_pre = unrotate_rope_fp32(k_rot, cos, sin)
    k_pre_deg = _project_subspace_fp32(
        k_pre,
        U_k_pre,
        k_base_pre,
        gamma=float(gamma),
        mode=mode,
        token_mask=token_mask,
    )
    k_rot_deg = apply_rope_fp32(k_pre_deg, cos, sin).to(dtype=orig_dtype)
    return _apply_mask_preserve_orig(k_rot, k_rot_deg, token_mask)


def degauss_value_tensor(
    v: torch.Tensor,
    U_v: torch.Tensor,
    v_base: torch.Tensor,
    gamma: float,
    mode: str = "joint",
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native value-space degaussing: V - gamma * P(V - v_base) in `fp32`.

    Guaranteed bit-exact identity when `gamma == 0.0`.
    """
    if float(gamma) == 0.0:
        return v.clone()

    orig_dtype = v.dtype
    v_deg = _project_subspace_fp32(
        v,
        U_v,
        v_base,
        gamma=float(gamma),
        mode=mode,
        token_mask=token_mask,
    ).to(dtype=orig_dtype)
    return _apply_mask_preserve_orig(v, v_deg, token_mask)


def naive_post_rope_degauss_key(
    k_rot: torch.Tensor,
    U_k_post: torch.Tensor,
    k_base_post: torch.Tensor,
    gamma: float,
    mode: str = "joint",
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Empirical negative control: naive post-RoPE key projection (violates RoPE equivariance)."""
    if float(gamma) == 0.0:
        return k_rot.clone()

    orig_dtype = k_rot.dtype
    k_deg = _project_subspace_fp32(
        k_rot,
        U_k_post,
        k_base_post,
        gamma=float(gamma),
        mode=mode,
        token_mask=token_mask,
    ).to(dtype=orig_dtype)
    return _apply_mask_preserve_orig(k_rot, k_deg, token_mask)
