from __future__ import annotations

import asyncio
import time
from typing import Any

import anthropic
import openai

from .utils import CostTracker, setup_logging

logger = setup_logging()

# Global semaphore to prevent overwhelming API rate limits across all phases
_global_llm_semaphore = asyncio.Semaphore(10)

cost_tracker = CostTracker()


def extraction_model(model: str) -> str:
    """Return the model to use for structured extraction tasks.

    Local and OpenRouter models use gpt-4o-mini for extraction (cheap, fast,
    reliable at JSON). This avoids wasting free OpenRouter quota on extraction.
    """
    if model.startswith("local:") or model.startswith("or:"):
        return "gpt-4o-mini"
    return model


async def call_llm(
    messages: list[dict[str, str]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Call an LLM and return the response with metadata. Detects provider from model name prefix."""
    start = time.monotonic()

    import os as _os

    _modal_url = _os.environ.get("MODAL_QWEN3_URL", "").strip()
    _modal_filter = _os.environ.get("MODAL_QWEN3_TAG_FILTER", "").strip().lower()
    _modal_model = _os.environ.get("MODAL_QWEN3_MODEL", "").strip()
    if _modal_url and _modal_filter and _modal_filter in model.lower() and _modal_model:
        ml = model.lower()
        thinking_mode = (
            "think" if ml.endswith(":think") else ("nothink" if ml.endswith(":nothink") else None)
        )
        async with _global_llm_semaphore:
            return await _call_modal_qwen3(
                messages,
                model,
                thinking_mode,
                _modal_url,
                temperature,
                max_tokens,
                start,
                _modal_model,
            )

    async with _global_llm_semaphore:
        if model.startswith("claude"):
            return await _call_anthropic(messages, model, temperature, max_tokens, start)
        elif model.startswith("gpt"):
            return await _call_openai(messages, model, temperature, max_tokens, start)
        elif model.startswith("local:"):
            return await _call_local(messages, model, temperature, max_tokens, start)
        elif model.startswith("or:"):
            return await _call_openrouter(messages, model, temperature, max_tokens, start)
        else:
            raise ValueError(f"Unknown model provider for model: {model}")


async def _call_anthropic(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    start: float,
) -> dict[str, Any]:
    """Call the Anthropic API with exponential backoff on rate limits."""
    client = anthropic.AsyncAnthropic()

    system_content = ""
    chat_messages: list[dict[str, str]] = []
    for msg in messages:
        if msg["role"] == "system":
            system_content = msg["content"]
        else:
            chat_messages.append(msg)

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_content,
                messages=chat_messages,  # type: ignore[arg-type]
            )
            latency_ms = (time.monotonic() - start) * 1000
            first_block = response.content[0] if response.content else None
            content = first_block.text if first_block and hasattr(first_block, "text") else ""
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            cost_tracker.track(model, input_tokens, output_tokens)
            return {
                "content": content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
            }
        except anthropic.RateLimitError:
            wait = 2**attempt
            logger.warning("Anthropic rate limit hit, retrying in %ds (attempt %d)", wait, attempt)
            await asyncio.sleep(wait)
        except anthropic.APIError as e:
            logger.error("Anthropic API error: %s", e)
            raise

    raise RuntimeError(f"Anthropic API failed after {max_retries} retries")


async def _call_openai(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    start: float,
) -> dict[str, Any]:
    """Call the OpenAI API with exponential backoff on rate limits."""
    client = openai.AsyncOpenAI()

    max_retries = 15
    # gpt-5.x and o-series models require max_completion_tokens instead of max_tokens
    use_max_completion = model.startswith(("gpt-5", "o1", "o3", "o4"))
    for attempt in range(max_retries):
        try:
            kwargs: dict[str, Any] = {"model": model, "messages": messages}
            if use_max_completion:
                kwargs["max_completion_tokens"] = max_tokens
            else:
                kwargs["temperature"] = temperature
                kwargs["max_tokens"] = max_tokens
            response = await client.chat.completions.create(**kwargs)
            latency_ms = (time.monotonic() - start) * 1000
            choice = response.choices[0]
            content = choice.message.content or ""
            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            cost_tracker.track(model, input_tokens, output_tokens)
            return {
                "content": content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
            }
        except openai.RateLimitError:
            import random

            wait = min(2**attempt + random.uniform(0, 2), 120)
            logger.warning("OpenAI rate limit hit, retrying in %.1fs (attempt %d)", wait, attempt)
            await asyncio.sleep(wait)
        except openai.InternalServerError:
            import random

            wait = min(2**attempt + random.uniform(0, 1), 60)
            logger.warning("OpenAI 500 error, retrying in %.1fs (attempt %d)", wait, attempt)
            await asyncio.sleep(wait)
        except openai.APIConnectionError:
            import random

            wait = min(2**attempt + random.uniform(0, 2), 120)
            logger.warning("OpenAI connection error, retrying in %.1fs (attempt %d)", wait, attempt)
            await asyncio.sleep(wait)
        except openai.APIError as e:
            logger.error("OpenAI API error: %s", e)
            raise

    raise RuntimeError(f"OpenAI API failed after {max_retries} retries")


def _get_thinking_prefix(ollama_model: str, mode: str) -> str:
    """Return the correct thinking mode prefix for a given model.

    Different model families use different mechanisms:
    - Qwen3/3.5: /think or /no_think in system prompt
    - Phi-4: <think> tags via jinja (handled by ollama)
    - DeepSeek-R1: CoT is built-in, suppress with "Do not use chain-of-thought"
    - Nemotron-3-Nano: reasoning model with built-in CoT
    """
    model_lower = ollama_model.lower()

    if "qwen" in model_lower:
        # Qwen3.5+/3.6 don't support /think /no_think soft switches.
        # Those are handled via API param (chat_template_kwargs.enable_thinking) in _call_local.
        if "qwen3.5" in model_lower or "qwen3.6" in model_lower:
            return ""
        return "/think\n" if mode == "think" else "/no_think\n"
    elif "phi" in model_lower:
        # phi4-mini distinction is architectural (reasoning vs instruct model):
        #   think    → phi4-mini-reasoning (natively reasoning, no prefix)
        #   nothink  → phi4-mini-instruct + explicit "answer directly" prefix
        # The nothink prefix is retained so C4+C5 stays consistent with C1-C3
        # nothink rows (which were collected with this prefix on the instruct model).
        if mode == "think":
            return ""
        return "Answer directly without showing your reasoning.\n"
    elif "deepseek-r1" in model_lower or "deepseek_r1" in model_lower:
        if mode == "think":
            return ""  # CoT is built-in
        else:
            return "Answer directly without chain-of-thought reasoning.\n"
    elif "nemotron" in model_lower:
        # Nemotron-Nano-9B-v2 (and v3 family) use explicit control tokens in the
        # system prompt: `/think` (default) or `/no_think` to disable reasoning.
        # The natural-language hint we used before did not actually toggle the
        # reasoning trace — only these tokens do.
        return "/think\n" if mode == "think" else "/no_think\n"
    else:
        if mode == "think":
            return "Think step by step before answering.\n"
        else:
            return "Answer directly and concisely.\n"


async def _call_local(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    start: float,
) -> dict[str, Any]:
    """Call a local Ollama model via its OpenAI-compatible API.

    Model format: "local:<ollama_model_name>" e.g. "local:qwen3:8b"
    Optional thinking mode suffix: "local:qwen3:8b:think" or "local:qwen3:8b:nothink"
    """
    parts = model.split(":", 2)  # ["local", "model_name", maybe "think/nothink"]
    ollama_model = parts[1] if len(parts) >= 2 else model
    thinking_mode = parts[2] if len(parts) >= 3 else None

    # Reconstruct model name for models with colons (e.g., "hf.co/unsloth/...")
    # Format: "local:hf.co/unsloth/model-GGUF:Q4_K_M" or "local:hf.co/...:Q4_K_M:think"
    if thinking_mode and thinking_mode not in ("think", "nothink"):
        ollama_model = f"{ollama_model}:{thinking_mode}"
        thinking_mode = None
    if ollama_model.endswith(":think"):
        ollama_model = ollama_model[:-6]
        thinking_mode = "think"
    elif ollama_model.endswith(":nothink"):
        ollama_model = ollama_model[:-8]
        thinking_mode = "nothink"

    adjusted_messages = list(messages)
    if thinking_mode:
        think_prefix = _get_thinking_prefix(ollama_model, thinking_mode)
        if think_prefix:
            for i, msg in enumerate(adjusted_messages):
                if msg["role"] == "system":
                    adjusted_messages[i] = {
                        "role": "system",
                        "content": think_prefix + msg["content"],
                    }
                    break

    import os as _os
    import re as _re_qwen

    ml = ollama_model.lower()
    modal_url = _os.environ.get("MODAL_QWEN3_URL", "").strip()
    modal_filter = _os.environ.get("MODAL_QWEN3_TAG_FILTER", "qwen3:4b").strip().lower()
    modal_model_id = _os.environ.get("MODAL_QWEN3_MODEL", "Qwen/Qwen3-4B").strip()
    if modal_url and modal_filter and modal_filter in ml:
        return await _call_modal_qwen3(
            adjusted_messages,
            model,
            thinking_mode,
            modal_url,
            temperature,
            max_tokens,
            start,
            modal_model_id,
        )

    # All qwen3.x: route through native /api/chat with top-level `think` flag.
    # On qwen3.5+/3.6 the OpenAI-compat shim silently ignores every documented
    # toggle. On qwen3:4b/8b/30b the soft switch works, but the OpenAI-compat
    # path still wastes the 1024-token budget on hidden thinking content that
    # the regex strip turns into empty visible responses; native API splits
    # thinking from content into separate fields.
    is_qwen_native = bool(thinking_mode) and bool(_re_qwen.match(r"qwen3(\.|:)", ml))
    if is_qwen_native:
        return await _call_local_native(
            adjusted_messages,
            ollama_model,
            model,
            thinking_mode,
            temperature,
            max_tokens,
            start,
        )

    client = openai.AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model=ollama_model,
                messages=adjusted_messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
            )
            latency_ms = (time.monotonic() - start) * 1000
            choice = response.choices[0]
            content = choice.message.content or ""

            import re as _re

            content = _re.sub(r"<think>.*?</think>", "", content, flags=_re.DOTALL).strip()

            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            cost_tracker.track(model, input_tokens, output_tokens)
            return {
                "content": content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
            }
        except openai.APIError as e:
            import random

            wait = min(2**attempt + random.uniform(0, 1), 30)
            logger.warning(
                "Local model error: %s, retrying in %.1fs (attempt %d)", e, wait, attempt
            )
            await asyncio.sleep(wait)

    raise RuntimeError(f"Local model {ollama_model} failed after {max_retries} retries")


async def _call_local_native(
    messages: list[dict[str, str]],
    ollama_model: str,
    full_model_id: str,
    thinking_mode: str | None,
    temperature: float,
    max_tokens: int,
    start: float,
) -> dict[str, Any]:
    """Native Ollama /api/chat call, used for qwen3.5+/3.6 where the OpenAI-compat
    shim ignores the thinking toggle. Sets top-level `think` field per Ollama 0.23+.

    Logs thinking_chars for diagnostics so callers can verify the toggle worked.
    """
    import re as _re

    import httpx

    think_flag = thinking_mode == "think"
    body: dict[str, Any] = {
        "model": ollama_model,
        "messages": messages,
        "stream": False,
        "think": think_flag,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }

    max_retries = 5
    # Explicit per-phase timeouts so a stuck connect/handshake fails fast,
    # but generation itself has 10 minutes of headroom for big thinking outputs.
    timeouts = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=timeouts) as c:
                r = await c.post("http://localhost:11434/api/chat", json=body)
                r.raise_for_status()
                data = r.json()
            latency_ms = (time.monotonic() - start) * 1000
            msg = data.get("message", {}) or {}
            content = msg.get("content", "") or ""
            thinking = msg.get("thinking", "") or ""

            content = _re.sub(r"<think>.*?</think>", "", content, flags=_re.DOTALL).strip()

            input_tokens = int(data.get("prompt_eval_count", 0) or 0)
            output_tokens = int(data.get("eval_count", 0) or 0)
            cost_tracker.track(full_model_id, input_tokens, output_tokens)

            # Diagnostic log: confirms whether thinking actually happened.
            # For nothink mode, thinking_chars should be 0 and latency should be ~1s.
            logger.debug(
                "qwen native call mode=%s thinking_chars=%d latency_ms=%.0f",
                thinking_mode,
                len(thinking),
                latency_ms,
            )

            return {
                "content": content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
                "_thinking_chars": len(thinking),
            }
        except (httpx.HTTPError, httpx.TimeoutException) as e:
            import random

            wait = min(2**attempt + random.uniform(0, 1), 30)
            logger.warning(
                "Local native API error: %s, retrying in %.1fs (attempt %d)", e, wait, attempt
            )
            await asyncio.sleep(wait)

    raise RuntimeError(f"Local native API for {ollama_model} failed after {max_retries} retries")


async def _call_modal_qwen3(
    messages: list[dict[str, str]],
    full_model_id: str,
    thinking_mode: str | None,
    modal_url: str,
    temperature: float,
    max_tokens: int,
    start: float,
    served_model_id: str = "Qwen/Qwen3-4B",
) -> dict[str, Any]:
    """Call Modal-deployed vLLM endpoint.

    vLLM (real, not Ollama-shim) honors extra_body.chat_template_kwargs.enable_thinking.
    For nothink mode we set enable_thinking=False; for think mode we let vLLM default.
    """
    base_url = modal_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    client = openai.AsyncOpenAI(base_url=base_url, api_key="modal")

    # Family-aware thinking-mode handling. Three mechanisms verified via Modal
    # tests against the official HF model cards:
    #   - Qwen3 family: extra_body.chat_template_kwargs.enable_thinking (vLLM)
    #   - Nemotron-Nano-9B-v2: /think or /no_think as its OWN system message
    #     prepended (the chat template recognizes it as a control directive;
    #     concatenating into an existing system prompt does NOT work)
    #   - Nemotron-3-Nano-4B-BF16: chat_template_kwargs.enable_thinking (same
    #     as Qwen) — has the nano_v3 reasoning parser plugin and template
    #     hooks that honor the kwarg
    model_blob = f"{full_model_id} {served_model_id}".lower()
    is_nemotron_9b = "nemotron-nano-9b" in model_blob or (
        "nemotron" in model_blob and "9b" in model_blob and "4b" not in model_blob
    )
    is_nemotron_4b = "nemotron-3-nano-4b" in model_blob or (
        "nemotron" in model_blob and "4b" in model_blob
    )

    extra_body: dict[str, Any] = {}
    effective_messages = messages
    if is_nemotron_9b and thinking_mode in ("think", "nothink"):
        token = "/think" if thinking_mode == "think" else "/no_think"
        # Insert as its OWN system message at the front. The 9b chat template
        # only recognizes /no_think when it stands alone as a system message;
        # concatenating into an existing system prompt silently fails (Ollama
        # parity reproduces this same failure mode).
        effective_messages = [{"role": "system", "content": token}, *messages]
    elif (is_nemotron_4b and thinking_mode == "nothink") or thinking_mode == "nothink":
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    max_retries = 5
    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(
                model=served_model_id,
                messages=effective_messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body or None,
                timeout=600.0,
            )
            latency_ms = (time.monotonic() - start) * 1000
            choice = resp.choices[0]
            content = choice.message.content or ""

            import re as _re

            # vLLM with --reasoning-parser qwen3 separates thinking into reasoning_content;
            # strip any inline <think> just in case.
            content = _re.sub(r"<think>.*?</think>", "", content, flags=_re.DOTALL).strip()

            usage = resp.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            cost_tracker.track(full_model_id, input_tokens, output_tokens)
            return {
                "content": content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
            }
        except openai.APIError as e:
            import random

            wait = min(2**attempt + random.uniform(0, 1), 30)
            logger.warning("Modal vLLM error: %s, retrying in %.1fs (attempt %d)", e, wait, attempt)
            await asyncio.sleep(wait)

    raise RuntimeError(f"Modal vLLM failed after {max_retries} retries")


async def _call_openrouter(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    start: float,
) -> dict[str, Any]:
    """Call OpenRouter's OpenAI-compatible API.

    Model format: "or:<openrouter_model_id>" e.g. "or:meta-llama/llama-3.3-70b-instruct:free"
    """
    import os

    or_model = model[3:]  # strip "or:" prefix

    client = openai.AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    )

    # Rate limit free models to ~18 req/min (3.5s between requests)
    if ":free" in or_model:
        await asyncio.sleep(3.5)

    if ":think" in model or "reasoning" in or_model.lower():
        max_tokens = max(max_tokens, 8000)

    max_retries = 15
    for attempt in range(max_retries):
        try:
            extra: dict[str, Any] = {}
            # Route Qwen models through Alibaba provider (cheaper)
            if "qwen" in or_model.lower():
                extra["extra_body"] = {"provider": {"order": ["Alibaba"]}}

            response = await client.chat.completions.create(
                model=or_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                **extra,
            )
            latency_ms = (time.monotonic() - start) * 1000
            if not response.choices:
                raise RuntimeError("Empty choices in OpenRouter response")
            choice = response.choices[0]
            content = choice.message.content or ""

            import re as _re

            content = _re.sub(r"<think>.*?</think>", "", content, flags=_re.DOTALL).strip()

            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            cost_tracker.track(model, input_tokens, output_tokens)
            return {
                "content": content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
            }
        except openai.RateLimitError:
            import random

            wait = min(2**attempt + random.uniform(0, 2), 120)
            logger.warning("OpenRouter rate limit, retrying in %.1fs (attempt %d)", wait, attempt)
            await asyncio.sleep(wait)
        except openai.APIConnectionError:
            import random

            wait = min(2**attempt + random.uniform(0, 2), 120)
            logger.warning(
                "OpenRouter connection error, retrying in %.1fs (attempt %d)", wait, attempt
            )
            await asyncio.sleep(wait)
        except openai.InternalServerError:
            import random

            wait = min(2**attempt + random.uniform(0, 1), 60)
            logger.warning("OpenRouter 500 error, retrying in %.1fs (attempt %d)", wait, attempt)
            await asyncio.sleep(wait)
        except openai.APIError as e:
            logger.error("OpenRouter API error: %s", e)
            raise

    raise RuntimeError(f"OpenRouter API failed after {max_retries} retries for {or_model}")
