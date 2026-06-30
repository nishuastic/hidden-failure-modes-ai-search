from __future__ import annotations

import argparse
import json
from typing import Any

from ..runner import (
    _summarize_anchoring,
    _summarize_availability,
    _summarize_confirmation,
    _summarize_framing,
)
from ..utils import RESULTS_DIR, safe_model_filename

_SUMMARIZERS = {
    "C1": _summarize_anchoring,
    "C2": _summarize_confirmation,
    "C3": _summarize_framing,
    "C4": _summarize_availability,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bias", required=True, choices=sorted(_SUMMARIZERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="full", choices=["pilot", "full"])
    args = ap.parse_args()

    path = RESULTS_DIR / args.bias / f"{safe_model_filename(args.model)}_evaluated.jsonl"
    if not path.exists():
        print(f"not found: {path}")
        return 1

    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            rows.append(json.loads(line))

    print(f"\n--- {args.bias} SUMMARY (model={args.model}, n={len(rows)}) ---")
    _SUMMARIZERS[args.bias](rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
