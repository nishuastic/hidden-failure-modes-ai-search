from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BackendInfo:
    name: str
    model_prefix: str
    env_vars: tuple[str, ...]
    examples: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""


BACKENDS: dict[str, BackendInfo] = {
    "openai": BackendInfo(
        name="openai",
        model_prefix="",
        env_vars=("OPENAI_API_KEY",),
        examples=("gpt-4o-mini", "gpt-3.5-turbo", "gpt-4.1-nano", "gpt-5.4-mini"),
        notes="Default for any model name without a known prefix.",
    ),
    "anthropic": BackendInfo(
        name="anthropic",
        model_prefix="claude-",
        env_vars=("ANTHROPIC_API_KEY",),
        examples=("claude-haiku-4-5-20251001",),
        notes="Routed by 'claude-' prefix in the model string.",
    ),
    "ollama": BackendInfo(
        name="ollama",
        model_prefix="local:",
        env_vars=(),
        examples=(
            "local:qwen3:4b:think",
            "local:llama3.1:8b",
            "local:hf.co/unsloth/gpt-oss-20b-GGUF:Q4_K_M",
        ),
        notes=(
            "Hits a local Ollama daemon at http://localhost:11434. "
            "Optional ':think' / ':nothink' suffix toggles reasoning mode. "
            "Set MODAL_QWEN3_URL to redirect specific tags to a Modal endpoint."
        ),
    ),
    "openrouter": BackendInfo(
        name="openrouter",
        model_prefix="or:",
        env_vars=("OPENROUTER_API_KEY",),
        examples=(
            "or:openai/gpt-oss-120b:free",
            "or:qwen/qwen3.5-27b:think",
        ),
        notes=(
            "Free-tier round-robin friendly. Subject to provider rate limits — "
            "the sweep wrappers retry with backoff. Note ':' / '/' in IDs are "
            "sanitized to '_' in result filenames."
        ),
    ),
    "modal": BackendInfo(
        name="modal",
        model_prefix="local:",  # routed via env var override on top of ollama dispatch
        env_vars=("MODAL_QWEN3_URL", "MODAL_QWEN3_TAG_FILTER", "MODAL_QWEN3_MODEL"),
        examples=("local:qwen3:4b:think  (with MODAL_QWEN3_URL=https://...modal.run/v1)",),
        notes=(
            "Self-hosted vLLM endpoint deployed via src/modal/deploy.py. "
            "MODAL_QWEN3_TAG_FILTER substring-matches the ollama tag to decide "
            "whether to route to Modal vs local Ollama."
        ),
    ),
}


def list_backends() -> str:
    """Return a human-readable summary for CLI ``--list-backends``."""
    lines = ["Available backends:\n"]
    for b in BACKENDS.values():
        envs = ", ".join(b.env_vars) if b.env_vars else "(none)"
        ex = "\n    ".join(b.examples) if b.examples else "(no examples)"
        lines.append(f"  {b.name:11s}  prefix={b.model_prefix or '(none)':10s}  env={envs}")
        lines.append(f"    examples:\n    {ex}")
        if b.notes:
            lines.append(f"    notes: {b.notes}")
        lines.append("")
    return "\n".join(lines)
