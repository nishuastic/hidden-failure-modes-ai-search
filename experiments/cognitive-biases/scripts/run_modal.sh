#!/usr/bin/env bash
# Single dispatcher for Modal deploys backed by the src.modal.MODELS registry.
#
# Usage:
#   scripts/run_modal.sh list
#   scripts/run_modal.sh deploy <short-name>
#   scripts/run_modal.sh deploy --all
#   scripts/run_modal.sh deploy --backend vllm|llamacpp
#   scripts/run_modal.sh stop <short-name>
#   scripts/run_modal.sh stop --all
#
# Short-names come from the src.modal.MODELS registry. The deploy entrypoint
# is src/modal/deploy.py; it reads MODAL_CONFIG and dispatches to vLLM or
# llama.cpp based on the registry entry's `backend` field.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DEPLOY_ENTRY="src/modal/deploy.py"
SLEEP_BETWEEN=8

usage() {
    sed -n '3,12p' "$0"
    exit "${1:-1}"
}

# Print "<short-name>\t<backend>\t<app_name>" for every entry in MODELS.
_enumerate() {
    uv run python - <<'PY'
from src.modal import MODELS, resolve
for name in MODELS:
    cfg = resolve(name)
    print(f"{name}\t{cfg['backend']}\t{cfg['app_name']}")
PY
}

_short_names_by_backend() {
    local want="$1"
    _enumerate | awk -F'\t' -v b="$want" '$2==b {print $1}'
}

_all_short_names() {
    _enumerate | awk -F'\t' '{print $1}'
}

_app_name_for() {
    local short="$1"
    _enumerate | awk -F'\t' -v n="$short" '$1==n {print $3}'
}

deploy_one() {
    local short="$1"
    echo
    echo "================================================================"
    echo "Modal deploy: ${short}"
    echo "================================================================"
    MODAL_CONFIG="${short}" uv run modal deploy "${DEPLOY_ENTRY}"
}

stop_one() {
    local short="$1"
    local app
    app="$(_app_name_for "$short")"
    if [ -z "$app" ]; then
        echo "!! Unknown short-name: ${short}" >&2
        return 1
    fi
    echo "Modal stop: ${app}"
    uv run modal app stop "${app}" --yes || true
}

cmd_list() {
    printf '%-32s %-10s %s\n' "SHORT-NAME" "BACKEND" "APP-NAME"
    _enumerate | awk -F'\t' '{printf "%-32s %-10s %s\n", $1, $2, $3}'
}

cmd_deploy() {
    [ $# -ge 1 ] || usage
    local targets=()
    if [ "$1" = "--all" ]; then
        while IFS= read -r line; do targets+=("$line"); done < <(_all_short_names)
    elif [ "$1" = "--backend" ]; then
        [ $# -ge 2 ] || { echo "!! --backend needs a value (vllm|llamacpp)"; exit 2; }
        while IFS= read -r line; do targets+=("$line"); done < <(_short_names_by_backend "$2")
        if [ "${#targets[@]}" -eq 0 ]; then
            echo "!! No models found for backend '$2'"; exit 2
        fi
    else
        targets=("$1")
    fi

    local n="${#targets[@]}"
    local i=0
    for short in "${targets[@]}"; do
        i=$((i+1))
        echo
        echo "[${i}/${n}] ${short}"
        deploy_one "${short}" || echo "!! Deploy failed for ${short} — continuing"
        if [ "$i" -lt "$n" ]; then sleep "${SLEEP_BETWEEN}"; fi
    done
}

cmd_stop() {
    [ $# -ge 1 ] || usage
    if [ "$1" = "--all" ]; then
        while IFS= read -r short; do stop_one "$short"; done < <(_all_short_names)
    else
        stop_one "$1"
    fi
}

[ $# -ge 1 ] || usage
sub="$1"; shift
case "$sub" in
    list)   cmd_list "$@" ;;
    deploy) cmd_deploy "$@" ;;
    stop)   cmd_stop "$@" ;;
    -h|--help|help) usage 0 ;;
    *) echo "!! Unknown subcommand: $sub" >&2; usage ;;
esac
