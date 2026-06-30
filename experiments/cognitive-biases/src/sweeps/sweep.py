from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..utils import IDEA_ROOT

LOGS_DIR = IDEA_ROOT / "logs"
ROOT = IDEA_ROOT


@dataclass
class ModelEntry:
    model_id: str
    display: str
    pre_pull: str | None = None


@dataclass
class SweepConfig:
    name: str
    biases: list[str]
    pre_run: list[list[str]]
    runner_flags: dict[str, Any]
    models: list[ModelEntry]


def load_config(path: Path) -> SweepConfig:
    with path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    models = [
        ModelEntry(
            model_id=m["model_id"],
            display=m.get("display", m["model_id"]),
            pre_pull=m.get("pre_pull"),
        )
        for m in raw.get("models", [])
    ]
    return SweepConfig(
        name=raw.get("name", path.stem),
        biases=list(raw.get("biases", ["C1", "C2", "C3", "C4"])),
        pre_run=[list(cmd) for cmd in raw.get("pre_run", [])],
        runner_flags=dict(raw.get("runner_flags", {})),
        models=models,
    )


def _runner_argv(model_id: str, bias: str, flags: dict[str, Any]) -> list[str]:
    argv = [
        "uv",
        "run",
        "python",
        "-m",
        "src.runner",
        "--bias",
        bias,
        "--model",
        model_id,
        "--mode",
        str(flags.get("mode", "full")),
    ]
    if (mc := flags.get("max_concurrent")) is not None:
        argv += ["--max-concurrent", str(mc)]
    if flags.get("skip_measure"):
        argv += ["--skip-measure"]
    if flags.get("measure_only"):
        argv += ["--measure-only"]
    if flags.get("retry_empty"):
        argv += ["--retry-empty"]
    return argv


def _ollama_pull(tag: str) -> bool:
    print(f"  [pull] {tag}", flush=True)
    return subprocess.run(["ollama", "pull", tag], cwd=ROOT).returncode == 0


def run_sweep(cfg: SweepConfig, *, dry_run: bool, name_filter: str | None) -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_path = LOGS_DIR / f"sweep_{cfg.name}_{stamp}.log"

    print(f"=== sweep: {cfg.name} ===")
    print(f"biases: {cfg.biases}")
    print(f"models: {len(cfg.models)}  (filter={name_filter or 'none'})")
    print(f"flags:  {cfg.runner_flags}")
    print(f"log:    {log_path.relative_to(ROOT)}")

    # Pre-run hooks (e.g. global ollama warmup).
    for cmd in cfg.pre_run:
        print(f"[pre_run] {' '.join(cmd)}")
        if not dry_run:
            subprocess.run(cmd, cwd=ROOT, check=False)

    failures: list[tuple[str, str, int]] = []
    total = 0
    for entry in cfg.models:
        if (
            name_filter
            and name_filter.lower() not in entry.display.lower()
            and name_filter.lower() not in entry.model_id.lower()
        ):
            continue
        if entry.pre_pull and not dry_run:
            _ollama_pull(entry.pre_pull)
        for bias in cfg.biases:
            total += 1
            argv = _runner_argv(entry.model_id, bias, cfg.runner_flags)
            print(f"\n[{total}] {entry.display} | {bias}")
            print("    $", " ".join(argv))
            if dry_run:
                continue
            with log_path.open("a") as logf:
                logf.write(f"\n=== {datetime.now(UTC).isoformat()} {entry.display} {bias} ===\n")
                logf.flush()
                rc = subprocess.run(
                    argv, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT
                ).returncode
            if rc != 0:
                failures.append((entry.display, bias, rc))
                print(f"    FAILED rc={rc}")
            else:
                print("    ok")
            time.sleep(0.5)

    print("\n=== summary ===")
    print(f"runs: {total}, failures: {len(failures)}")
    for d, b, rc in failures:
        print(f"  FAIL {d} {b} rc={rc}")
    return 0 if not failures else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path, help="Path to sweep YAML")
    ap.add_argument("--dry-run", action="store_true", help="Print commands, don't execute")
    ap.add_argument("--filter", help="Substring filter on model display/id")
    ap.add_argument("--biases", help="Override biases (comma-separated)")
    args = ap.parse_args()

    cfg_path: Path = args.config
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path).resolve()
    if not cfg_path.exists():
        print(f"config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = load_config(cfg_path)
    if args.biases:
        cfg.biases = [b.strip() for b in args.biases.split(",") if b.strip()]
    return run_sweep(cfg, dry_run=args.dry_run, name_filter=args.filter)


if __name__ == "__main__":
    sys.exit(main())
