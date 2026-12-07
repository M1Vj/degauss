"""Ungated HuggingFace model loader and unified Transformers 4.x/5.x DynamicCache adapter."""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from degauss.config import MODEL_SPECS, ModelSpec


@dataclasses.dataclass
class LoadedModel:
    """Container for a loaded causal LM, tokenizer, spec, and runtime metadata."""

    spec: ModelSpec
    model: Any
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    weight_precision: str = "bfloat16"


def make_dynamic_cache() -> DynamicCache:
    """Create a fresh DynamicCache compatible with transformers 4.x and 5.x."""
    return DynamicCache()


def cache_num_layers(cache: Any) -> int:
    """Return number of populated layers in a DynamicCache or legacy KV tuple."""
    if cache is None:
        return 0
    if hasattr(cache, "layers"):
        return len(cache.layers)
    if hasattr(cache, "key_cache"):
        return len(cache.key_cache)
    if isinstance(cache, (tuple, list)):
        return len(cache)
    raise TypeError(f"Unsupported cache type: {type(cache).__name__}")


def get_layer_kv(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Read `(K, V)` tensors for `layer_idx` across transformers 4.x, 5.x, and tuple caches."""
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    if isinstance(cache, (tuple, list)):
        k, v = cache[layer_idx]
        return k, v
    raise TypeError(f"Unsupported cache type: {type(cache).__name__}")


def set_layer_kv(cache: Any, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
    """Replace `(K, V)` tensors for `layer_idx` cleanly across transformers 4.x and 5.x."""
    if hasattr(cache, "layers"):
        if layer_idx < len(cache.layers):
            cache.layers[layer_idx].keys = k
            cache.layers[layer_idx].values = v
        else:
            cache.update(k, v, layer_idx)
        return

    if hasattr(cache, "key_cache"):
        if layer_idx < len(cache.key_cache):
            cache.key_cache[layer_idx] = k
            cache.value_cache[layer_idx] = v
            if layer_idx == 0 and hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = int(k.shape[-2])
        else:
            cache.update(k, v, layer_idx)
        return

    raise TypeError(f"Cache of type {type(cache).__name__} does not support in-place layer mutation.")


def cache_seq_len(cache: Any) -> int:
    """Return cached sequence length (number of stored positions)."""
    n_layers = cache_num_layers(cache)
    if n_layers == 0:
        return 0
    for idx in range(n_layers):
        k, _ = get_layer_kv(cache, idx)
        if k is not None and k.numel() > 0:
            return int(k.shape[-2])
    return 0


def clone_dynamic_cache(cache: Any) -> DynamicCache:
    """Deep-clone any supported KV cache into a fresh DynamicCache."""
    new_cache = make_dynamic_cache()
    n_layers = cache_num_layers(cache)
    for idx in range(n_layers):
        k, v = get_layer_kv(cache, idx)
        if k is not None and v is not None:
            new_cache.update(k.clone(), v.clone(), idx)
    return new_cache


def slice_cache(cache: Any, end_pos: int) -> DynamicCache:
    """Return a cloned DynamicCache truncated to positions `[:end_pos]`."""
    if end_pos < 0:
        raise ValueError(f"end_pos must be non-negative, got {end_pos}")
    new_cache = make_dynamic_cache()
    n_layers = cache_num_layers(cache)
    for idx in range(n_layers):
        k, v = get_layer_kv(cache, idx)
        if k is not None and v is not None:
            new_cache.update(
                k[:, :, :end_pos, :].clone(),
                v[:, :, :end_pos, :].clone(),
                idx,
            )
    return new_cache


def select_compute_dtype(preferred: torch.dtype | None = None) -> torch.dtype:
    """Choose optimal low-precision weight dtype for the active CUDA arch (fp16 on Turing sm<8, bf16 on sm>=8)."""
    if preferred is not None:
        if preferred == torch.bfloat16 and torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            if major < 8:
                return torch.float16
        return preferred
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def load_model(
    slug: str,
    device: str = "auto",
    dtype: torch.dtype | None = torch.bfloat16,
    attn_implementation: str | None = None,
) -> LoadedModel:
    """Load an ungated HuggingFace causal LM with all family-specific guardrails applied."""
    if slug not in MODEL_SPECS:
        raise KeyError(f"Unknown model slug {slug!r}. Available: {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[slug]
    dtype = select_compute_dtype(dtype)

    tokenizer = AutoTokenizer.from_pretrained(spec.repo_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    resolved_attn = attn_implementation
    if resolved_attn is None and spec.has_sliding_window:
        # Gemma-2 requires softcapping-safe attention; prefer FA2 on CUDA if available else eager.
        has_fa2 = importlib.util.find_spec("flash_attn") is not None and torch.cuda.is_available()
        resolved_attn = "flash_attention_2" if has_fa2 else "eager"

    load_kwargs: dict[str, Any] = {}
    weight_precision = str(dtype).replace("torch.", "")

    # VRAM-adaptive honest quantization fallback ONLY when >=7B models land on <=16GB GPUs (e.g., T4);
    # H100/G4/A100/L4 (>=24GB) always run full unquantized bf16 weights (and 14B on >=36GB runs full bf16).
    use_4bit = False
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        est_bf16_gb = 30.0 if spec.num_layers >= 44 else (19.0 if spec.head_dim >= 256 else (15.5 if spec.hidden_size >= 3072 else 3.5))
        if vram_gb < (est_bf16_gb + 4.5):
            use_4bit = True

    if use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        load_kwargs["device_map"] = "auto"
        weight_precision = f"nf4_4bit_compute_{str(dtype).replace('torch.', '')}"
    else:
        from_pretrained_sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
        if "dtype" in from_pretrained_sig.parameters:
            load_kwargs["dtype"] = dtype
        else:
            load_kwargs["torch_dtype"] = dtype
        if device == "auto" and torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"

    if resolved_attn is not None:
        load_kwargs["attn_implementation"] = resolved_attn

    model = AutoModelForCausalLM.from_pretrained(spec.repo_id, **load_kwargs)

    # Family-specific guardrails
    if spec.use_cache_explicit:
        model.config.use_cache = True
    if spec.has_sliding_window:
        if hasattr(model.config, "cache_implementation"):
            model.config.cache_implementation = "dynamic"
        if getattr(model, "generation_config", None) is not None and hasattr(
            model.generation_config, "cache_implementation"
        ):
            model.generation_config.cache_implementation = "dynamic"

    if "device_map" not in load_kwargs:
        target = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        model = model.to(target)

    model.eval()
    actual_device = next(model.parameters()).device
    return LoadedModel(
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        device=actual_device,
        dtype=dtype,
        weight_precision=weight_precision,
    )


def forward_with_cache(
    loaded: LoadedModel | Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    position_ids: torch.Tensor | None = None,
    use_cache: bool = True,
    logits_to_keep: int | None = 1,
    output_hidden_states: bool = False,
) -> Any:
    """Unified forward pass enforcing DynamicCache (Gemma-2), explicit use_cache (OLMo-2), and logits_to_keep."""
    model = loaded.model if isinstance(loaded, LoadedModel) else loaded

    if use_cache and past_key_values is None:
        past_key_values = make_dynamic_cache()

    sig = inspect.signature(model.forward)
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "use_cache": bool(use_cache),
        "output_hidden_states": bool(output_hidden_states),
    }
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if past_key_values is not None:
        if "cache" in sig.parameters:
            kwargs["cache"] = past_key_values
        else:
            kwargs["past_key_values"] = past_key_values
    if position_ids is not None:
        kwargs["position_ids"] = position_ids

    if logits_to_keep is not None:
        if "logits_to_keep" in sig.parameters:
            kwargs["logits_to_keep"] = int(logits_to_keep)
        elif "num_logits_to_keep" in sig.parameters:
            kwargs["num_logits_to_keep"] = int(logits_to_keep)

    return model(**kwargs)
