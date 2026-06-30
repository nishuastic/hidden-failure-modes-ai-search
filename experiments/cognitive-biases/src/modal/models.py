from __future__ import annotations

from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_TEMPLATES_DIR = _HERE / "templates"

DEFAULTS: dict[str, dict[str, Any]] = {
    "vllm": {
        "max_model_len": 16384,
        "max_inputs": 32,
        "gpu_memory_utilization": 0.92,
        "gpu": "L40S",
    },
    "llamacpp": {
        "max_model_len": 16384,
        "max_inputs": 16,
        "n_gpu_layers": -1,
        "gpu": "L40S",
    },
}

MODELS: dict[str, dict[str, Any]] = {
    "qwen3-4b": dict(
        backend="vllm",
        model_name="Qwen/Qwen3-4B",
        gpu="L4",
        reasoning_parser="qwen3",
        timeout_minutes=15,
        startup_timeout_minutes=10,
    ),
    "qwen3-30b-a3b-think": dict(
        backend="vllm",
        model_name="Qwen/Qwen3-30B-A3B-Thinking-2507",
        gpu="A100-80GB",
        reasoning_parser="qwen3",
    ),
    "qwen3-5-27b-think": dict(
        backend="vllm",
        model_name="Qwen/Qwen3.5-27B",
        gpu="A100-80GB",
        reasoning_parser="qwen3",
    ),
    "qwen3-6-35b-a3b-think": dict(
        backend="vllm",
        model_name="Qwen/Qwen3.6-35B-A3B-FP8",
        gpu="A100-80GB",
        reasoning_parser="qwen3",
    ),
    "phi4-14b": dict(
        backend="vllm",
        model_name="microsoft/phi-4",
        gpu="A100-80GB",
    ),
    "gemma3-12b-it": dict(
        backend="vllm",
        model_name="google/gemma-3-12b-it-qat-q4_0-unquantized",
        gpu="L40S",
    ),
    "gemma3-27b-it": dict(
        backend="vllm",
        model_name="google/gemma-3-27b-it",
        gpu="A100-80GB",
    ),
    "gemma-4-26b-a4b-it": dict(
        backend="vllm",
        model_name="google/gemma-4-26B-A4B-it",
        gpu="A100-80GB",
        transformers_override="git+https://github.com/huggingface/transformers.git@main",
    ),
    "granite-3-3-8b": dict(
        backend="vllm",
        model_name="ibm-granite/granite-3.3-8b-instruct",
        gpu="L40S",
    ),
    "nemotron-3-nano-4b": dict(
        backend="vllm",
        model_name="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        gpu="L4",
        gpu_memory_utilization=0.9,
        reasoning_parser="nano_v3",
        reasoning_parser_plugin_repo="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        reasoning_parser_plugin_file="nano_v3_reasoning_parser.py",
        extra_vllm_args=["--trust-remote-code", "--mamba_ssm_cache_dtype", "float32"],
    ),
    "nemotron-nano-9b-v2": dict(
        backend="vllm",
        model_name="nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        gpu="L40S",
        extra_vllm_args=[
            "--trust-remote-code",
            "--mamba_ssm_cache_dtype",
            "float32",
            "--max-num-seqs",
            "64",
        ],
    ),
    "command-r7b-q4km": dict(
        backend="llamacpp",
        hf_repo="mradermacher/c4ai-command-r7b-12-2024-GGUF",
        hf_filename="c4ai-command-r7b-12-2024.Q4_K_M.gguf",
        gpu="L4",
    ),
    "deepseek-r1-7b-q4km": dict(
        backend="llamacpp",
        hf_repo="unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        hf_filename="DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
    ),
    "gemma-3-27b-it-q4km": dict(
        backend="llamacpp",
        hf_repo="unsloth/gemma-3-27b-it-GGUF",
        hf_filename="gemma-3-27b-it-Q4_K_M.gguf",
        gpu="A100-80GB",
    ),
    "llama-3-1-8b-instruct-q4km": dict(
        backend="llamacpp",
        hf_repo="unsloth/Llama-3.1-8B-Instruct-GGUF",
        hf_filename="Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        gpu="L4",
    ),
    "nemotron-3-nano-4b-q4km": dict(
        backend="llamacpp",
        hf_repo="nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
        hf_filename="NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf",
        gpu="L4",
    ),
    "nemotron-nano-9b-v2-q4km": dict(
        backend="llamacpp",
        hf_repo="unsloth/NVIDIA-Nemotron-Nano-9B-v2-GGUF",
        hf_filename="NVIDIA-Nemotron-Nano-9B-v2-Q4_K_M.gguf",
    ),
    "phi4-mini-instruct-q4km": dict(
        backend="llamacpp",
        hf_repo="unsloth/Phi-4-mini-instruct-GGUF",
        hf_filename="Phi-4-mini-instruct-Q4_K_M.gguf",
    ),
    "phi4-mini-reasoning-q4km": dict(
        backend="llamacpp",
        hf_repo="unsloth/Phi-4-mini-reasoning-GGUF",
        hf_filename="Phi-4-mini-reasoning-Q4_K_M.gguf",
    ),
}


def _app_name(short_name: str, backend: str) -> str:
    suffix = "lcpp" if backend == "llamacpp" else "vllm"
    return f"{short_name}-{suffix}"


def resolve(short_name: str) -> dict[str, Any]:
    """Merge a per-model entry over its backend defaults and add derived fields.

    Returns a fresh dict; never mutates :data:`MODELS` or :data:`DEFAULTS`.
    """
    if short_name not in MODELS:
        raise KeyError(f"Unknown model {short_name!r}. Known: {sorted(MODELS)}")
    entry = MODELS[short_name]
    backend = entry.get("backend", "vllm")
    if backend not in DEFAULTS:
        raise ValueError(f"Unknown backend {backend!r} for model {short_name!r}.")
    cfg: dict[str, Any] = {**DEFAULTS[backend], **entry}
    cfg["app_name"] = _app_name(short_name, backend)
    template = cfg.get("chat_template")
    if template:
        template_path = _TEMPLATES_DIR / template
        if not template_path.exists():
            raise FileNotFoundError(f"chat_template not found: {template_path}")
        # Store path relative to project root (parent of src/), matching the
        # old YAML's `chat_template_path` convention used by deploy.py.
        proj_root = _HERE.parent.parent
        cfg["chat_template_path"] = str(template_path.relative_to(proj_root))
    return cfg


__all__ = ["DEFAULTS", "MODELS", "resolve"]
