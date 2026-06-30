from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .backends import list_backends


def _delegate(module: str, argv: list[str]) -> int:
    """Invoke a sibling ``python -m`` module by tweaking sys.argv."""
    saved = sys.argv
    sys.argv = [module, *argv]
    try:
        if module == "src.runner":
            from . import runner

            runner.main()
            return 0
        if module == "src.sweeps.sweep":
            from .sweeps import sweep

            return sweep.main()
        if module == "src.batch.measure":
            from .batch import measure

            measure.main() if hasattr(measure, "main") else None
            return 0
        raise SystemExit(f"unknown module: {module}")
    finally:
        sys.argv = saved


# c3 (framing) has a richer dedicated module in analyses/framing.py (Wilcoxon + Cohen's d
# breakdowns); the others use the generic bias_summary. "c3" and "framing" both route there.
_BIAS_REPORTS = {"c1", "c2", "c4"}
_DEDICATED_REPORTS = {"c3", "framing", "primacy_vs_trust", "mitigations"}


def _cmd_analyze(argv: list[str]) -> int:
    import subprocess

    ap = argparse.ArgumentParser(prog="src analyze")
    ap.add_argument(
        "report",
        choices=sorted(_BIAS_REPORTS | _DEDICATED_REPORTS),
        help="Which analysis report to print",
    )
    args, rest = ap.parse_known_args(argv)

    if args.report in _BIAS_REPORTS:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "src.analyses.bias_summary",
                "--bias",
                args.report.upper(),
                *rest,
            ],
        ).returncode

    module = "framing" if args.report == "c3" else args.report
    return subprocess.run(
        [sys.executable, "-m", f"src.analyses.{module}", *rest],
    ).returncode


def _cmd_deploy_modal(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="src deploy-modal")
    ap.add_argument("--config", required=True, help="Path to a src/modal/configs/*.yaml")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"config not found: {cfg_path}", file=sys.stderr)
        return 2
    print(f"To deploy:\n  MODAL_CONFIG={cfg_path} modal deploy src/modal/deploy.py")
    print(f"To stop:\n  modal app stop $(grep app_name {cfg_path} | awk '{{print $2}}') --yes")
    return 0


def _cmd_batch(argv: list[str]) -> int:
    """batch submit | check | parse — wraps src.batch.measure CLI."""
    if not argv or argv[0] not in {"submit", "check", "parse"}:
        print("usage: src batch {submit|check|parse} [...]", file=sys.stderr)
        return 2
    # measure.py uses sys.argv[1] as the verb (submit/check/parse).
    saved = sys.argv
    sys.argv = ["src.batch.measure", *argv]
    try:
        from .batch import measure

        # Most batch_measure.py implementations dispatch in __main__; emulate it.
        if hasattr(measure, "main"):
            measure.main()
        return 0
    finally:
        sys.argv = saved


def main() -> int:
    # Manual top-level routing so each subcommand gets its own argparse.
    args = sys.argv[1:]
    if not args or args[0] in {"-h", "--help"}:
        print("subcommands: run | sweep | batch | analyze | deploy-modal | list-backends")
        print("see README.md for full usage")
        return 0

    cmd, rest = args[0], args[1:]

    if cmd == "list-backends":
        print(list_backends())
        return 0
    if cmd == "run":
        return _delegate("src.runner", rest)
    if cmd == "sweep":
        return _delegate("src.sweeps.sweep", rest)
    if cmd == "batch":
        return _cmd_batch(rest)
    if cmd == "analyze":
        return _cmd_analyze(rest)
    if cmd == "deploy-modal":
        return _cmd_deploy_modal(rest)

    print(f"unknown subcommand: {cmd} — run with --help for options", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
