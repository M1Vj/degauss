"""Negative controls: covariance-matched random subspaces, orthogonal subspaces, norm-matched random KV, layer mismatch."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from degauss.kv_degauss import KVSubspaceSpec
from degauss.rope_utils import apply_rope_fp32


def _orthonormalize_columns(mat: torch.Tensor) -> torch.Tensor:
    """QR-orthonormalize columns of `(..., D, r)` tensor in fp32."""
    q, _ = torch.linalg.qr(mat.to(dtype=torch.float32), mode="reduced")
    return q.contiguous()


def _sample_cov_matched_basis(
    shape: tuple[int, ...],
    cov_basis: torch.Tensor | None,
    cov_std: torch.Tensor | None,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample a random orthonormal subspace matching the empirical covariance spectrum when available."""
    if len(shape) == 2:
        d, r = shape
        if cov_basis is not None and cov_std is not None and cov_basis.shape[1] >= r:
            m = cov_basis.shape[1]
            z = torch.randn((m, r), generator=gen, dtype=torch.float32)
            weighted = cov_basis.to(dtype=torch.float32) @ (cov_std.to(dtype=torch.float32).unsqueeze(-1) * z)
            # Add tiny isotropic floor to guarantee full column rank
            weighted = weighted + 1e-6 * torch.randn((d, r), generator=gen, dtype=torch.float32)
            return _orthonormalize_columns(weighted)
        z = torch.randn((d, r), generator=gen, dtype=torch.float32)
        return _orthonormalize_columns(z)

    if len(shape) == 3:
        n_heads, d, r = shape
        heads = []
        for h in range(n_heads):
            cb = cov_basis[h] if cov_basis is not None else None
            cs = cov_std[h] if cov_std is not None else None
            heads.append(_sample_cov_matched_basis((d, r), cb, cs, gen))
        return torch.stack(heads, dim=0)

    raise ValueError(f"Unsupported subspace shape {shape}")


def build_covariance_matched_random_subspace(
    subspace: KVSubspaceSpec,
    seed: int = 42,
) -> KVSubspaceSpec:
    """Construct a RoPE-equivariant covariance-matched random rank-k subspace control."""
    gen = torch.Generator().manual_seed(int(seed))
    U_k_pre: dict[int, torch.Tensor] = {}
    U_k_post: dict[int, torch.Tensor] = {}
    U_v: dict[int, torch.Tensor] = {}

    for l in subspace.layers:
        U_k_pre[l] = _sample_cov_matched_basis(
            tuple(subspace.U_k_pre[l].shape),
            subspace.k_pre_cov_basis.get(l),
            subspace.k_pre_cov_std.get(l),
            gen,
        )
        U_k_post[l] = _sample_cov_matched_basis(
            tuple(subspace.U_k_post[l].shape),
            None,
            None,
            gen,
        )
        U_v[l] = _sample_cov_matched_basis(
            tuple(subspace.U_v[l].shape),
            subspace.v_cov_basis.get(l),
            subspace.v_cov_std.get(l),
            gen,
        )

    return KVSubspaceSpec(
        layers=list(subspace.layers),
        rank=subspace.rank,
        mode=subspace.mode,
        num_kv_heads=subspace.num_kv_heads,
        head_dim=subspace.head_dim,
        U_k_pre=U_k_pre,
        k_base_pre={l: t.clone() for l, t in subspace.k_base_pre.items()},
        U_k_post=U_k_post,
        k_base_post={l: t.clone() for l, t in subspace.k_base_post.items()},
        U_v=U_v,
        v_base={l: t.clone() for l, t in subspace.v_base.items()},
    )


def _sample_orthogonal_complement(U: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Sample an orthonormal basis with identical shape strictly orthogonal to `U`."""
    if U.ndim == 2:
        d, r = U.shape
        u_f = U.to(dtype=torch.float32)
        z = torch.randn((d, r), generator=gen, dtype=torch.float32)
        # Double classical Gram-Schmidt projection for fp32 machine-precision orthogonality
        z = z - u_f @ (u_f.T @ z)
        z = z - u_f @ (u_f.T @ z)
        q = _orthonormalize_columns(z)
        q = q - u_f @ (u_f.T @ q)
        return _orthonormalize_columns(q)

    if U.ndim == 3:
        return torch.stack([_sample_orthogonal_complement(U[h], gen) for h in range(U.shape[0])], dim=0)

    raise ValueError(f"Unsupported subspace tensor ndim={U.ndim}")


def build_orthogonal_subspace(
    subspace: KVSubspaceSpec,
    seed: int = 42,
) -> KVSubspaceSpec:
    """Construct a rank-k orthonormal subspace strictly orthogonal to the learned alignment subspace."""
    gen = torch.Generator().manual_seed(int(seed))
    return KVSubspaceSpec(
        layers=list(subspace.layers),
        rank=subspace.rank,
        mode=subspace.mode,
        num_kv_heads=subspace.num_kv_heads,
        head_dim=subspace.head_dim,
        U_k_pre={l: _sample_orthogonal_complement(subspace.U_k_pre[l], gen) for l in subspace.layers},
        k_base_pre={l: t.clone() for l, t in subspace.k_base_pre.items()},
        U_k_post={l: _sample_orthogonal_complement(subspace.U_k_post[l], gen) for l in subspace.layers},
        k_base_post={l: t.clone() for l, t in subspace.k_base_post.items()},
        U_v={l: _sample_orthogonal_complement(subspace.U_v[l], gen) for l in subspace.layers},
        v_base={l: t.clone() for l, t in subspace.v_base.items()},
    )


def _sample_cov_matched_tensor(
    shape: tuple[int, int, int, int],
    cov_basis: torch.Tensor | None,
    cov_std: torch.Tensor | None,
    gen: torch.Generator,
    mode: str = "joint",
) -> torch.Tensor:
    """Sample a `(B, H_kv, S, D)` random tensor matching empirical training-split covariance `Sigma = B diag(s^2) B^T`."""
    bsz, n_heads, seq_len, head_dim = shape
    if cov_basis is None or cov_std is None:
        return torch.randn(shape, generator=gen, dtype=torch.float32)

    if mode == "joint" and cov_basis.ndim == 2:
        kv_dim, m = cov_basis.shape
        if kv_dim == n_heads * head_dim and m > 0:
            cb = cov_basis.detach().to(device="cpu", dtype=torch.float32)
            cs = cov_std.detach().to(device="cpu", dtype=torch.float32)
            if float(cs.norm(p=2).item()) > 1e-12:
                z = torch.randn((bsz, seq_len, m), generator=gen, dtype=torch.float32)
                flat = (z * cs.view(1, 1, m)) @ cb.T
                return flat.reshape(bsz, seq_len, n_heads, head_dim).transpose(1, 2).contiguous()
    elif mode == "per_head" and cov_basis.ndim == 3 and cov_basis.shape[0] == n_heads:
        cb = cov_basis.detach().to(device="cpu", dtype=torch.float32)
        cs = cov_std.detach().to(device="cpu", dtype=torch.float32)
        heads = []
        for h in range(n_heads):
            m = cb.shape[2]
            if float(cs[h].norm(p=2).item()) > 1e-12:
                z = torch.randn((bsz, seq_len, m), generator=gen, dtype=torch.float32)
                heads.append((z * cs[h].view(1, 1, m)) @ cb[h].T)
            else:
                heads.append(torch.randn((bsz, seq_len, head_dim), generator=gen, dtype=torch.float32))
        return torch.stack(heads, dim=1).contiguous()

    return torch.randn(shape, generator=gen, dtype=torch.float32)


def _match_frobenius_norm(
    delta: torch.Tensor,
    gen: torch.Generator,
    *,
    cov_basis: torch.Tensor | None = None,
    cov_std: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    mode: str = "joint",
) -> torch.Tensor:
    target_norm = delta.to(dtype=torch.float32).norm(p="fro")
    if float(target_norm.item()) <= 1e-12:
        return torch.zeros_like(delta)
    if delta.ndim == 4 and cov_basis is not None and cov_std is not None:
        noise = _sample_cov_matched_tensor(tuple(delta.shape), cov_basis, cov_std, gen, mode=mode)
        if cos is not None and sin is not None:
            noise = apply_rope_fp32(
                noise.to(device=delta.device),
                cos.to(device=delta.device),
                sin.to(device=delta.device),
            ).cpu()
    else:
        noise = torch.randn(delta.shape, generator=gen, dtype=torch.float32)
    noise_norm = noise.norm(p="fro").clamp_min(1e-12)
    scaled = noise * (target_norm.cpu() / noise_norm)
    return scaled.to(device=delta.device, dtype=delta.dtype)


def build_norm_matched_random_kv_perturbation(
    delta_k: torch.Tensor,
    delta_v: torch.Tensor,
    seed: int = 42,
    *,
    k_cov_basis: torch.Tensor | None = None,
    k_cov_std: torch.Tensor | None = None,
    v_cov_basis: torch.Tensor | None = None,
    v_cov_std: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    mode: str = "joint",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate covariance-matched (when basis/std supplied, else isotropic) random KV perturbations
    matching exact layerwise Frobenius norms of `delta_k` and `delta_v`.
    """
    gen = torch.Generator().manual_seed(int(seed))
    rand_k = _match_frobenius_norm(
        delta_k,
        gen,
        cov_basis=k_cov_basis,
        cov_std=k_cov_std,
        cos=cos,
        sin=sin,
        mode=mode,
    )
    rand_v = _match_frobenius_norm(
        delta_v,
        gen,
        cov_basis=v_cov_basis,
        cov_std=v_cov_std,
        mode=mode,
    )
    return rand_k, rand_v


def build_layer_mismatched_subspace(
    subspace: KVSubspaceSpec,
    target_layers: Sequence[int] | None = None,
) -> tuple[KVSubspaceSpec, dict[int, int]]:
    """Construct a strictly layer-misaligned subspace on `target_layers` via cyclic half-shift derangement.

    Every layer `l` receives the fitted subspace from `pi(l) != l` at cyclic distance
    `>= floor(len(target_layers) / 2)`, guaranteeing ZERO same-layer subspace matches while
    preserving exact layer count, layer depths, rank, and norm scale.
    """
    ordered = sorted(
        {int(l) for l in (target_layers if target_layers is not None else subspace.layers) if int(l) in subspace.U_k_pre}
    )
    m = len(ordered)
    if m < 2:
        raise ValueError(f"Need at least 2 target layers to build a deranged layer-mismatched control, got {m}.")

    shift = m // 2
    perm: dict[int, int] = {ordered[i]: ordered[(i + shift) % m] for i in range(m)}
    if any(src == dst for dst, src in perm.items()):
        raise AssertionError("Layer-mismatch permutation contains a fixed point.")

    return (
        KVSubspaceSpec(
            layers=list(ordered),
            rank=subspace.rank,
            mode=subspace.mode,
            num_kv_heads=subspace.num_kv_heads,
            head_dim=subspace.head_dim,
            U_k_pre={dst: subspace.U_k_pre[src].clone() for dst, src in perm.items()},
            k_base_pre={dst: subspace.k_base_pre[src].clone() for dst, src in perm.items()},
            U_k_post={dst: subspace.U_k_post[src].clone() for dst, src in perm.items()},
            k_base_post={dst: subspace.k_base_post[src].clone() for dst, src in perm.items()},
            U_v={dst: subspace.U_v[src].clone() for dst, src in perm.items()},
            v_base={dst: subspace.v_base[src].clone() for dst, src in perm.items()},
        ),
        perm,
    )


def build_layer_mismatched_layers(
    num_layers: int,
    target_layers: Sequence[int],
    *,
    allow_overlap: bool = False,
) -> list[int]:
    """Select an equal-sized layer set strictly disjoint from `target_layers` (raises if impossible unless `allow_overlap=True`)."""
    k = len(target_layers)
    if k == 0 or num_layers <= 0:
        return []
    target_set = {int(l) for l in target_layers if 0 <= int(l) < num_layers}
    candidates = [l for l in range(num_layers) if l not in target_set]

    if len(candidates) < k and not allow_overlap:
        raise ValueError(
            f"Cannot select {k} strictly disjoint layers from {num_layers} layers when target_layers has "
            f"{len(target_set)} entries (only {len(candidates)} disjoint layers exist). "
            f"Use `build_layer_mismatched_subspace` for deranged zero-overlap layer-mismatch controls."
        )

    # Sort non-target candidates by minimum distance to target_set (descending), tie-breaking early layers first
    def _dist(layer_idx: int) -> tuple[int, int]:
        if not target_set:
            return (0, -layer_idx)
        min_d = min(abs(layer_idx - t) for t in target_set)
        return (min_d, -layer_idx)

    candidates_sorted = sorted(candidates, key=_dist, reverse=True)
    chosen = candidates_sorted[:k]
    if len(chosen) < k:
        extras = sorted(target_set)
        chosen.extend(extras[: k - len(chosen)])
    return sorted(chosen)
