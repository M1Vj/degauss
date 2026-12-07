"""Residual-stream difference-in-means extraction, linear and spherical steering hooks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from degauss.models import LoadedModel, forward_with_cache
from degauss.rope_utils import compute_position_ids


def _get_decoder_layers(model_or_loaded: LoadedModel | Any) -> Any:
    model = model_or_loaded.model if isinstance(model_or_loaded, LoadedModel) else model_or_loaded
    base = getattr(model, "model", model)
    if hasattr(base, "layers"):
        return base.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(f"Could not find decoder layers on {type(model).__name__}")


def _last_non_pad_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    """Return the index of the last non-pad token for each row (works for left or right padding)."""
    seq_len = attention_mask.shape[1]
    rev = attention_mask.flip(dims=[1]).long()
    offset_from_end = rev.argmax(dim=1)
    has_any = attention_mask.sum(dim=1) > 0
    idx = (seq_len - 1) - offset_from_end
    return torch.where(has_any, idx, torch.zeros_like(idx))


def extract_steering_vectors_with_stats(
    loaded: LoadedModel,
    pos_prompts: list[str],
    neg_prompts: list[str],
    layer_indices: list[int] | None = None,
    batch_size: int = 8,
) -> tuple[dict[int, torch.Tensor], dict[int, float]]:
    """Extract unit-normalized difference-in-means steering vectors and median residual norms at the final non-pad token."""
    if not pos_prompts or not neg_prompts:
        raise ValueError("Both pos_prompts and neg_prompts must be non-empty.")

    num_layers = loaded.spec.num_layers
    selected = list(range(num_layers)) if layer_indices is None else list(layer_indices)

    def _collect_mean_and_norms(prompts: list[str]) -> tuple[dict[int, torch.Tensor], dict[int, list[float]]]:
        sums: dict[int, torch.Tensor] = {}
        norms: dict[int, list[float]] = {idx: [] for idx in selected}
        count = 0
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            enc = loaded.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            input_ids = enc["input_ids"].to(loaded.device)
            attention_mask = enc["attention_mask"].to(loaded.device)
            position_ids = compute_position_ids(attention_mask, past_len=0)

            with torch.no_grad():
                outputs = forward_with_cache(
                    loaded,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    logits_to_keep=1,
                    output_hidden_states=True,
                )

            last_idx = _last_non_pad_indices(attention_mask)
            batch_rows = torch.arange(input_ids.shape[0], device=loaded.device)
            hidden_states = outputs.hidden_states
            for layer_idx in selected:
                # hidden_states[0] is token embedding; hidden_states[layer_idx + 1] is layer output
                hs = hidden_states[layer_idx + 1]
                vecs = hs[batch_rows, last_idx, :].to(dtype=torch.float32)
                norms[layer_idx].extend(vecs.norm(p=2, dim=-1).detach().cpu().tolist())
                batch_sum = vecs.sum(dim=0)
                if layer_idx not in sums:
                    sums[layer_idx] = batch_sum
                else:
                    sums[layer_idx] = sums[layer_idx] + batch_sum
            count += input_ids.shape[0]
        return {idx: total / float(count) for idx, total in sums.items()}, norms

    pos_means, pos_norms = _collect_mean_and_norms(pos_prompts)
    neg_means, neg_norms = _collect_mean_and_norms(neg_prompts)

    vectors: dict[int, torch.Tensor] = {}
    layer_residual_norms: dict[int, float] = {}
    for layer_idx in selected:
        diff = pos_means[layer_idx] - neg_means[layer_idx]
        norm = diff.norm(p=2)
        if float(norm.item()) > 1e-12:
            vectors[layer_idx] = (diff / norm).detach()
        else:
            vectors[layer_idx] = torch.zeros_like(diff).detach()
        all_n = pos_norms[layer_idx] + neg_norms[layer_idx]
        layer_residual_norms[layer_idx] = float(np.median(all_n)) if all_n else 1.0
    return vectors, layer_residual_norms


def extract_steering_vectors(
    loaded: LoadedModel,
    pos_prompts: list[str],
    neg_prompts: list[str],
    layer_indices: list[int] | None = None,
    batch_size: int = 8,
) -> dict[int, torch.Tensor]:
    """Extract unit-normalized difference-in-means steering vectors at the final non-pad token."""
    vectors, _ = extract_steering_vectors_with_stats(
        loaded,
        pos_prompts,
        neg_prompts,
        layer_indices=layer_indices,
        batch_size=batch_size,
    )
    return vectors


def build_random_direction_steering_vectors(
    vectors: dict[int, torch.Tensor],
    seed: int = 42,
    orthogonal_to_target: bool = True,
) -> dict[int, torch.Tensor]:
    """Construct norm-matched random steering directions (optionally orthogonal to each target vector)."""
    gen = torch.Generator().manual_seed(int(seed))
    rand_vecs: dict[int, torch.Tensor] = {}
    for layer_idx in sorted(vectors.keys()):
        v = vectors[layer_idx].detach().to(dtype=torch.float32)
        target_norm = float(v.norm(p=2).item())
        if target_norm <= 1e-12:
            rand_vecs[layer_idx] = torch.zeros_like(v)
            continue
        z = torch.randn(v.shape, generator=gen, dtype=torch.float32).to(device=v.device)
        if orthogonal_to_target and v.numel() > 1:
            v_hat = v / target_norm
            z = z - (z @ v_hat) * v_hat
            z = z - (z @ v_hat) * v_hat
        z_norm = float(z.norm(p=2).item())
        if z_norm <= 1e-12:
            rand_vecs[layer_idx] = torch.zeros_like(v)
        else:
            rand_vecs[layer_idx] = (z * (target_norm / z_norm)).detach()
    return rand_vecs


def calibrate_steering_vectors(
    loaded: LoadedModel,
    vectors: dict[int, torch.Tensor],
    val_prompts: Sequence[str],
    pos_conts: Sequence[str],
    neg_conts: Sequence[str],
    *,
    temperature: float = 1.0,
    lam_cal: float = 2.0,
    layer_residual_norms: dict[int, float] | None = None,
    rms_scale_budget: float | None = 0.08,
    steering_mode: str = "linear",
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Optionally scale steering vectors to a documented fraction of layer residual norm and
    orient their sign on held-out validation prompts so instantaneous susceptibility
    `chi_e = [m_empty(+lam_cal) - m_empty(-lam_cal)] / (2 * lam_cal) >= 0`.
    """
    from degauss.hysteresis import score_multi_token_magnetization

    if not val_prompts:
        raise ValueError("val_prompts must be non-empty for steering sign calibration.")
    if lam_cal <= 0.0:
        raise ValueError(f"lam_cal must be > 0, got {lam_cal}")

    scaled_vecs: dict[int, torch.Tensor] = {}
    n_layers = max(1, len(vectors))
    per_layer_frac = (float(rms_scale_budget) / (n_layers ** 0.5)) if rms_scale_budget is not None else None
    eff_norms: list[float] = []
    res_norms_used: list[float] = []

    for l_idx, vec in vectors.items():
        v_f = vec.detach().to(dtype=torch.float32)
        v_norm = float(v_f.norm(p=2).item())
        if v_norm > 1e-12:
            v_unit = v_f / v_norm
        else:
            v_unit = torch.zeros_like(v_f)
        if layer_residual_norms is not None and per_layer_frac is not None and l_idx in layer_residual_norms:
            r_med = max(float(layer_residual_norms[l_idx]), 1e-3)
            scale = per_layer_frac * r_med
            v_out = v_unit * scale
            res_norms_used.append(r_med)
        else:
            v_out = v_f
        eff_norms.append(float(v_out.norm(p=2).item()))
        scaled_vecs[l_idx] = v_out.detach()

    # Evaluate zero-history instantaneous magnetization m_empty(+lam_cal) and m_empty(-lam_cal)
    m_plus_vals: list[float] = []
    m_minus_vals: list[float] = []
    for prompt in val_prompts:
        enc = loaded.tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
        ids = enc["input_ids"].to(loaded.device)
        mask = enc["attention_mask"].to(loaded.device)
        pos = compute_position_ids(mask, past_len=0)
        with torch.no_grad():
            base_out = forward_with_cache(
                loaded, input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1
            )
            base_cache = base_out.past_key_values
            with ResidualSteeringContext(loaded, scaled_vecs, lam=+float(lam_cal), mode=steering_mode):
                mp, _ = score_multi_token_magnetization(
                    loaded, ids, mask, base_cache, pos_conts, neg_conts, temperature=temperature, position_ids=pos
                )
            with ResidualSteeringContext(loaded, scaled_vecs, lam=-float(lam_cal), mode=steering_mode):
                mm, _ = score_multi_token_magnetization(
                    loaded, ids, mask, base_cache, pos_conts, neg_conts, temperature=temperature, position_ids=pos
                )
        m_plus_vals.append(float(mp[0].item()))
        m_minus_vals.append(float(mm[0].item()))

    m_plus_mean = float(np.mean(m_plus_vals))
    m_minus_mean = float(np.mean(m_minus_vals))
    raw_chi_e = (m_plus_mean - m_minus_mean) / (2.0 * float(lam_cal))
    sign_flipped = bool(raw_chi_e < 0.0)

    if sign_flipped:
        calibrated_vecs = {l_idx: (-v).detach() for l_idx, v in scaled_vecs.items()}
        calibrated_chi_e = -raw_chi_e
    else:
        calibrated_vecs = scaled_vecs
        calibrated_chi_e = raw_chi_e

    report: dict[str, Any] = {
        "raw_chi_e": float(raw_chi_e),
        "calibrated_chi_e": float(calibrated_chi_e),
        "sign_flipped": sign_flipped,
        "lam_cal": float(lam_cal),
        "n_val_prompts": len(val_prompts),
        "m_empty_plus_raw": m_plus_mean,
        "m_empty_minus_raw": m_minus_mean,
        "steering_scale_mode": "rms_normalized" if (layer_residual_norms is not None and rms_scale_budget is not None) else "unit_norm",
        "rms_scale_budget": float(rms_scale_budget) if rms_scale_budget is not None else None,
        "per_layer_rms_fraction": float(per_layer_frac) if per_layer_frac is not None else None,
        "layer_residual_norm_median_mean": float(np.mean(res_norms_used)) if res_norms_used else None,
        "effective_vec_norm_mean": float(np.mean(eff_norms)) if eff_norms else 0.0,
    }
    return calibrated_vecs, report


def apply_spherical_rotation(
    h: torch.Tensor,
    direction: torch.Tensor,
    theta: float,
) -> torch.Tensor:
    """Exact norm-preserving geodesic rotation in span(h, direction) (arXiv:2602.08169).

    Rotates each activation vector `h` toward unit `direction` by angle `theta` radians
    while preserving `||h||_2` identically.
    """
    if float(theta) == 0.0:
        return h.clone()

    orig_dtype = h.dtype
    h_f = h.to(dtype=torch.float32)
    u = direction.to(device=h.device, dtype=torch.float32)
    u_norm = u.norm(p=2)
    if float(u_norm.item()) < 1e-12:
        return h.clone()
    u = u / u_norm

    r = h_f.norm(p=2, dim=-1, keepdim=True)
    safe_r = r.clamp_min(1e-12)
    h_hat = h_f / safe_r

    # Expand u to broadcast with h_hat
    view_shape = (1,) * (h_f.ndim - 1) + (u.shape[-1],)
    u_b = u.view(view_shape)

    proj = (h_hat * u_b).sum(dim=-1, keepdim=True)
    u_perp = u_b - proj * h_hat
    perp_norm = u_perp.norm(p=2, dim=-1, keepdim=True)

    valid = (r > 1e-12) & (perp_norm > 1e-8)
    u_perp_hat = u_perp / perp_norm.clamp_min(1e-12)

    theta_t = torch.tensor(float(theta), device=h.device, dtype=torch.float32)
    h_rot_hat = torch.cos(theta_t) * h_hat + torch.sin(theta_t) * u_perp_hat
    h_rot = r * h_rot_hat

    out = torch.where(valid, h_rot, h_f)
    return out.to(dtype=orig_dtype)


class ResidualSteeringContext:
    """Context manager applying linear or spherical residual steering to selected decoder layers."""

    def __init__(
        self,
        model: LoadedModel | Any,
        vectors: dict[int, torch.Tensor],
        lam: float,
        mode: str = "linear",
        token_slice: slice | None = None,
        spherical_scale: float = 0.15,
    ) -> None:
        if mode not in ("linear", "spherical"):
            raise ValueError(f"Unsupported steering mode {mode!r}; expected 'linear' or 'spherical'.")
        self._model = model
        self.vectors = vectors
        self.lam = float(lam)
        self.mode = mode
        self.token_slice = token_slice
        self.spherical_scale = float(spherical_scale)
        self._handles: list[Any] = []

    def _make_hook(self, vec: torch.Tensor):
        lam = self.lam
        mode = self.mode
        tok_slice = self.token_slice
        sph_scale = self.spherical_scale

        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if lam == 0.0:
                return output

            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            v_dev = vec.to(device=h.device, dtype=torch.float32)

            if tok_slice is not None:
                h_target = h[:, tok_slice, :]
            else:
                h_target = h

            if mode == "linear":
                h_mod = (h_target.to(dtype=torch.float32) + lam * v_dev).to(dtype=h.dtype)
            else:
                h_mod = apply_spherical_rotation(h_target, v_dev, theta=lam * sph_scale)

            if tok_slice is not None:
                h_new = h.clone()
                h_new[:, tok_slice, :] = h_mod
            else:
                h_new = h_mod

            if is_tuple:
                return (h_new,) + output[1:]
            return h_new

        return _hook

    def __enter__(self) -> ResidualSteeringContext:
        layers = _get_decoder_layers(self._model)
        self._handles = []
        for layer_idx, vec in self.vectors.items():
            handle = layers[layer_idx].register_forward_hook(self._make_hook(vec))
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles = []
