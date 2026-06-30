# Modal deployment runner

Deploys open-source LLMs on Modal with two serving backends behind one
OpenAI-compatible HTTP endpoint:

- **vLLM** (BF16/FP8 safetensors via Hugging Face) — high-throughput primary.
- **llama.cpp** (GGUF Q4_K_M via Hugging Face) — lighter alternative; faster
  cold-start and fits smaller GPUs.

## Layout

```
src/modal/
  __init__.py         # re-exports MODELS / resolve from models.py
  models.py           # single Python registry: DEFAULTS + 19 model entries
  deploy.py           # unified runner — detects backend from resolved config
  templates/          # chat templates for base (non-IT) models (currently empty)
```

The package lives under `src/` so its import path is `src.modal`, which does
not collide with the PyPI `modal` package on `sys.path` (the previous
shadow-bridge hack in `__init__.py` is gone).

`models.py` stores only the per-model overrides; everything common
(`max_model_len`, `max_inputs`, `gpu_memory_utilization`, `n_gpu_layers`,
default `gpu`) lives in `DEFAULTS`. `app_name` is auto-derived as
`f"{short}-vllm"` or `f"{short}-lcpp"`. Call `resolve(short_name)` to get
the merged dict that `deploy.py` consumes.

## Deploying

Use the dispatcher in `scripts/run_modal.sh`:

```bash
scripts/run_modal.sh list                              # show registry
scripts/run_modal.sh deploy qwen3-30b-a3b-think        # one model
scripts/run_modal.sh deploy --backend vllm             # all vLLM models
scripts/run_modal.sh deploy --all                      # everything
scripts/run_modal.sh stop qwen3-30b-a3b-think
```

Direct invocation still works (short-name only — no file paths anymore):

```bash
MODAL_CONFIG=qwen3-30b-a3b-think uv run modal deploy src/modal/deploy.py
uv run modal app stop <app_name> --yes
```

## Listing models

```python
from src.modal import MODELS, resolve
for name in MODELS:
    cfg = resolve(name)
    print(name, "->", cfg["app_name"], cfg["backend"], cfg["gpu"])
```

`MODELS` is the dict-of-dicts defined in `src/modal/models.py`. To add a new
model, append an entry; defaults from `DEFAULTS[backend]` fill in the rest.

## Registry schema

Backend defaults (merged in by `resolve()`):

| Backend | gpu | max_model_len | max_inputs | other |
|---|---|---|---|---|
| `vllm` | `L40S` | `16384` | `32` | `gpu_memory_utilization: 0.92` |
| `llamacpp` | `L40S` | `16384` | `16` | `n_gpu_layers: -1` |

Per-entry fields (all optional unless noted):

| Field | Notes |
|---|---|
| `backend` | required: `vllm` or `llamacpp` |
| `model_name` | required for vllm — HF repo id |
| `hf_repo` / `hf_filename` | required for llamacpp — GGUF on HF |
| `gpu` | overrides backend default, e.g. `L4`, `A100-80GB` |
| `max_model_len` / `max_inputs` / `gpu_memory_utilization` / `n_gpu_layers` | override defaults |
| `timeout_minutes` / `startup_timeout_minutes` / `scaledown_minutes` | Modal lifecycle |
| `vllm_version` / `llama_cpp_python_version` | pin the runtime (override deploy.py defaults; no current model sets these) |

### vLLM-only
- `reasoning_parser` — e.g. `qwen3`, `nano_v3`
- `reasoning_parser_plugin_repo` / `reasoning_parser_plugin_file` — for vLLM
  parsers that ship as `.py` files inside an HF repo (Nemotron-3-Nano-4B).
- `transformers_override` — pip spec (`git+...` or version) installed AFTER
  vLLM to pick up brand-new architectures (e.g. Gemma 4).
- `chat_template` — short name resolved against `src/modal/templates/`. Base
  (non-IT) models ship with no chat template and vLLM refuses to chat-render
  without one; add a template here if deploying a base model.
- `extra_vllm_args` — list of extra CLI tokens (e.g. `--trust-remote-code`,
  `--mamba_ssm_cache_dtype float32` for Mamba hybrids like Nemotron).

### llama.cpp-only
- `chat_format` — optional llama-cpp built-in chat-format hint

The image installs `llama-cpp-python[server]` from the prebuilt CUDA wheel
index (`abetlen.github.io/llama-cpp-python/whl/cu124`) — compiling from source
on cold-start would add minutes per deploy.

## Observed deployment notes

Non-exhaustive notes from observed behaviour — pinned versions are in `uv.lock`.

- **Gemma 4 26B A4B (vLLM):** Use the IT variant. The BASE variant degenerates
  into repetitive output under paraphrased document inputs.
- **Nemotron-3-Nano-4B (vLLM):** Requires both the `nano_v3` reasoning parser
  and a plugin `.py` fetched via `hf_hub_download` at serve time, passed via
  `--reasoning-parser-plugin`. Also needs `--trust-remote-code` and
  `--mamba_ssm_cache_dtype float32` (set via `extra_vllm_args` in the registry).
  Reasoning toggle is `chat_template_kwargs.enable_thinking` via `extra_body`.
- **Nemotron-Nano-9B-v2 (vLLM):** Reasoning toggle is `/think` and `/no_think`
  system message keywords baked into the chat template — no `--reasoning-parser`
  flag needed. Requires `--trust-remote-code` and `--mamba_ssm_cache_dtype float32`.
- **Granite 3.3 8B (vLLM):** L4 (24 GB) can become KV-cache-bound at higher
  concurrency. L40S (48 GB) doubles KV capacity and allows more parallel requests.
- **gemma3-27b-it:** Available as vLLM (BF16, ~54 GB, needs A100-80GB) and
  llama.cpp (GGUF Q4_K_M, ~15 GB, fits L40S, much faster cold-start).
## Smoke test (no deploy, no cost)

```bash
uv run python -c "from src.modal import MODELS, resolve; print(len(MODELS)); print(resolve('qwen3-4b'))"
```
