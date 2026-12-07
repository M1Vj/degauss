"""Experiment configuration, model specifications, deterministic seeding, and manifest utilities."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """Verified open-weight model specification and architecture guardrails."""

    slug: str
    repo_id: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    rope_type: str = "default"
    use_cache_explicit: bool = False
    has_k_norm: bool = False
    has_sliding_window: bool = False
    sliding_window: int | None = None
    logits_to_keep_one: bool = False

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen2.5-1.5b": ModelSpec(
        slug="qwen2.5-1.5b",
        repo_id="Qwen/Qwen2.5-1.5B-Instruct",
        num_layers=28,
        hidden_size=1536,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        rope_theta=1_000_000.0,
    ),
    "qwen2.5-7b": ModelSpec(
        slug="qwen2.5-7b",
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        num_layers=28,
        hidden_size=3584,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        rope_theta=1_000_000.0,
    ),
    "qwen2.5-14b": ModelSpec(
        slug="qwen2.5-14b",
        repo_id="Qwen/Qwen2.5-14B-Instruct",
        num_layers=48,
        hidden_size=5120,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        rope_theta=1_000_000.0,
    ),
    "llama3.1-8b": ModelSpec(
        slug="llama3.1-8b",
        repo_id="NousResearch/Meta-Llama-3.1-8B-Instruct",
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rope_theta=500_000.0,
        rope_type="llama3",
    ),
    "olmo2-7b": ModelSpec(
        slug="olmo2-7b",
        repo_id="allenai/OLMo-2-1124-7B-Instruct",
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=128,
        rope_theta=500_000.0,
        use_cache_explicit=True,
        has_k_norm=True,
    ),
    "gemma2-9b": ModelSpec(
        slug="gemma2-9b",
        repo_id="unsloth/gemma-2-9b-it",
        num_layers=42,
        hidden_size=3584,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=256,
        rope_theta=10_000.0,
        has_sliding_window=True,
        sliding_window=4096,
        logits_to_keep_one=True,
    ),
    "qwen3-8b": ModelSpec(
        slug="qwen3-8b",
        repo_id="Qwen/Qwen3-8B",
        num_layers=36,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rope_theta=1_000_000.0,
        has_k_norm=True,
    ),
}


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    """Frozen pre-registered hyperparameters for DEGAUSS protocols."""

    seed: int = 42
    tau_1a: int = 32
    tau1_1b: int = 24
    tau2_1b: int = 24
    lambda_grid_points: int = 21
    lambda_max: float = 3.0
    degauss_ranks: tuple[int, ...] = (1, 2, 4, 8)
    degauss_gammas: tuple[float, ...] = (0.5, 1.0)
    bootstrap_B: int = 2000
    max_lease_seconds: int = 2400

    def lambda_grid(self) -> np.ndarray:
        """Return the symmetric probe field grid [-lambda_max, +lambda_max]."""
        return np.linspace(
            -float(self.lambda_max),
            float(self.lambda_max),
            int(self.lambda_grid_points),
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_git_sha(cwd: str | Path | None = None) -> str:
    env_sha = os.environ.get("DEGAUSS_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _get_transformers_version() -> str:
    try:
        import transformers

        return str(getattr(transformers, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def write_manifest(
    output_path: str | os.PathLike[str],
    *,
    stage: str,
    model_slug: str | None = None,
    config: ExperimentConfig | dict[str, Any] | None = None,
    artifact_paths: list[str | os.PathLike[str]] | None = None,
    wall_clock_seconds: float | None = None,
    cu_spent: float | None = None,
    model_revision: str | None = None,
    extra: dict[str, Any] | None = None,
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Write a privacy-clean, schema-consistent JSON manifest with artifact SHA-256 hashes."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cfg_dict: dict[str, Any] | None
    if isinstance(config, ExperimentConfig):
        cfg_dict = config.to_dict()
    elif isinstance(config, dict):
        cfg_dict = dict(config)
    else:
        cfg_dict = None

    artifact_hashes: dict[str, str] = {}
    if artifact_paths:
        for p in artifact_paths:
            path_obj = Path(p)
            if path_obj.is_file():
                artifact_hashes[path_obj.name] = sha256_file(path_obj)

    manifest: dict[str, Any] = {
        "schema_version": "degauss_manifest_v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage": stage,
        "git_sha": _get_git_sha(repo_root),
        "model_slug": model_slug,
        "model_repo_id": MODEL_SPECS[model_slug].repo_id if model_slug in MODEL_SPECS else None,
        "model_revision": model_revision,
        "runtime": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
            "cuda_available": bool(torch.cuda.is_available()),
            "transformers_version": _get_transformers_version(),
        },
        "config": cfg_dict,
        "wall_clock_seconds": float(wall_clock_seconds) if wall_clock_seconds is not None else None,
        "cu_spent": float(cu_spent) if cu_spent is not None else None,
        "artifact_sha256": artifact_hashes,
        "extra": extra or {},
    }

    tmp_path = out_file.with_suffix(out_file.suffix + ".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(out_file)
    return manifest
