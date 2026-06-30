from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

_BAKE_PREFIX = "MDL_CFG_"
_INSIDE_CONTAINER = bool(os.environ.get("MODAL_TASK_ID"))
_THIS_DIR = Path(__file__).resolve().parent
_PROJ_ROOT = _THIS_DIR.parent.parent


def _load_from_registry() -> dict[str, Any]:
    # deploy.py is executed by Modal as a top-level script (e.g.
    # ``modal deploy src/modal/deploy.py``), so relative imports don't work.
    # Add the project root to sys.path and import via the absolute path.
    import sys

    if str(_PROJ_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJ_ROOT))
    from src.modal.models import resolve

    cfg_name = os.environ.get("MODAL_CONFIG")
    if not cfg_name:
        raise RuntimeError("MODAL_CONFIG must be a model short-name from src.modal.MODELS.")
    try:
        return resolve(cfg_name)
    except KeyError as exc:
        raise RuntimeError(str(exc)) from exc


def _load_from_baked_env() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in os.environ.items():
        if k.startswith(_BAKE_PREFIX):
            out[k[len(_BAKE_PREFIX) :].lower()] = json.loads(v)
    return out


def _load_config() -> dict[str, Any]:
    if any(k.startswith(_BAKE_PREFIX) for k in os.environ):
        return _load_from_baked_env()
    return _load_from_registry()


CFG = _load_config()
BACKEND: str = CFG.get("backend", "vllm")
APP_NAME: str = CFG["app_name"]
GPU_TYPE: str = CFG["gpu"]
MAX_MODEL_LEN: int = int(CFG["max_model_len"])
MAX_INPUTS: int = int(CFG.get("max_inputs", 32))
TIMEOUT_MIN: int = int(CFG.get("timeout_minutes", 30))
STARTUP_TIMEOUT_MIN: int = int(CFG.get("startup_timeout_minutes", 20))
SCALEDOWN_MIN: int = int(CFG.get("scaledown_minutes", 10))

SERVE_PORT = 8000
MINUTES = 60

# Bake the resolved config into env so the container side rehydrates it.
_image_env: dict[str, str] = {}
for _k, _v in CFG.items():
    _image_env[f"{_BAKE_PREFIX}{_k.upper()}"] = json.dumps(_v)


def _build_vllm_image() -> modal.Image:
    vllm_version = CFG.get("vllm_version", "0.19.0")
    transformers_override = CFG.get("transformers_override")
    chat_template_path = CFG.get("chat_template_path")
    image = (
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install(f"vllm=={vllm_version}")
    )
    if transformers_override:
        if transformers_override.startswith("git+"):
            image = image.apt_install("git")
        image = image.uv_pip_install(transformers_override, extra_options="--upgrade")
    if chat_template_path and not _INSIDE_CONTAINER:
        local_template = _PROJ_ROOT / chat_template_path
        if not local_template.exists():
            raise FileNotFoundError(f"chat_template_path missing: {local_template}")
        image = image.add_local_file(
            str(local_template),
            remote_path="/root/chat_template.jinja",
            copy=True,
        )
    return image.env({**_image_env, "HF_XET_HIGH_PERFORMANCE": "1"})


def _build_llamacpp_image() -> modal.Image:
    lcpp_version = CFG.get("llama_cpp_python_version", "0.3.23")
    return (
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .apt_install("git", "wget")
        .pip_install(
            "huggingface_hub[hf_transfer]>=0.24",
            "uvicorn",
            "fastapi",
            "sse-starlette",
            "pydantic-settings",
            "starlette-context",
        )
        .pip_install(
            f"llama-cpp-python[server]=={lcpp_version}",
            extra_options=(
                "--extra-index-url=https://abetlen.github.io/llama-cpp-python/whl/cu124"
            ),
        )
        .env({**_image_env, "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    )


if BACKEND == "vllm":
    image = _build_vllm_image()
    _volumes = {
        "/root/.cache/huggingface": modal.Volume.from_name(
            "huggingface-cache", create_if_missing=True
        ),
        "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True),
    }
elif BACKEND == "llamacpp":
    image = _build_llamacpp_image()
    _volumes = {
        "/root/.cache/huggingface": modal.Volume.from_name(
            "huggingface-cache", create_if_missing=True
        ),
    }
else:
    raise ValueError(f"Unknown backend: {BACKEND!r} (expected 'vllm' or 'llamacpp')")


app = modal.App(APP_NAME)
_hf_secret = modal.Secret.from_name("huggingface")


def _vllm_cmd() -> list[str]:
    cmd = [
        "vllm",
        "serve",
        CFG["model_name"],
        "--served-model-name",
        CFG["model_name"],
        "--host",
        "0.0.0.0",
        "--port",
        str(SERVE_PORT),
        "--uvicorn-log-level=info",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(CFG.get("gpu_memory_utilization", 0.92)),
    ]
    if CFG.get("reasoning_parser"):
        cmd += ["--reasoning-parser", CFG["reasoning_parser"]]
    plugin_repo = CFG.get("reasoning_parser_plugin_repo")
    plugin_file = CFG.get("reasoning_parser_plugin_file")
    if plugin_repo and plugin_file:
        from huggingface_hub import hf_hub_download

        plugin_path = hf_hub_download(repo_id=plugin_repo, filename=plugin_file)
        cmd += ["--reasoning-parser-plugin", plugin_path]
    if CFG.get("chat_template_path"):
        cmd += ["--chat-template", "/root/chat_template.jinja"]
    cmd += list(CFG.get("extra_vllm_args", []))
    return cmd


def _llamacpp_cmd() -> list[str]:
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(repo_id=CFG["hf_repo"], filename=CFG["hf_filename"])
    cmd = [
        "python",
        "-m",
        "llama_cpp.server",
        "--host",
        "0.0.0.0",
        "--port",
        str(SERVE_PORT),
        "--model",
        model_path,
        "--n_ctx",
        str(MAX_MODEL_LEN),
        "--n_gpu_layers",
        str(CFG.get("n_gpu_layers", -1)),
        "--n_threads",
        "8",
    ]
    if CFG.get("chat_format"):
        cmd += ["--chat_format", CFG["chat_format"]]
    return cmd


@app.function(
    image=image,
    gpu=GPU_TYPE,
    scaledown_window=SCALEDOWN_MIN * MINUTES,
    timeout=TIMEOUT_MIN * MINUTES,
    secrets=[_hf_secret],
    volumes=_volumes,  # type: ignore[arg-type]
)
@modal.concurrent(max_inputs=MAX_INPUTS)
@modal.web_server(port=SERVE_PORT, startup_timeout=STARTUP_TIMEOUT_MIN * MINUTES)
def serve() -> None:
    import subprocess

    cmd = _vllm_cmd() if BACKEND == "vllm" else _llamacpp_cmd()
    print(" ".join(cmd))
    if BACKEND == "vllm":
        subprocess.Popen(" ".join(cmd), shell=True)
    else:
        subprocess.Popen(cmd)
