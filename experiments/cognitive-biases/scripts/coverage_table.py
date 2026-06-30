from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path("results")
BIASES = ["C1", "C2", "C3", "C4"]

RESPONSES_SUFFIX = "_responses.jsonl"
EVALUATED_SUFFIX = "_evaluated.jsonl"


def count_records(path: Path) -> int:
    """Count non-empty JSONL records in a file (0 if the file is absent)."""
    if not path.exists():
        return 0
    n = 0
    with path.open() as fp:
        for line in fp:
            if line.strip():
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    continue
                n += 1
    return n


def discover_models() -> list[str]:
    """Derive model names from *_responses.jsonl filenames across all bias dirs."""
    models: set[str] = set()
    for bias in BIASES:
        bias_dir = RESULTS_DIR / bias
        if not bias_dir.is_dir():
            continue
        for f in bias_dir.iterdir():
            if f.name.endswith(RESPONSES_SUFFIX):
                models.add(f.name[: -len(RESPONSES_SUFFIX)])
            elif f.name.endswith(EVALUATED_SUFFIX):
                models.add(f.name[: -len(EVALUATED_SUFFIX)])
    return sorted(models)


def main() -> None:
    models = discover_models()
    print(f"Models with results: {len(models)} | biases: {', '.join(BIASES)}")
    print("Each cell = responses / evaluated (- if absent)")
    print()
    print("| Model | " + " | ".join(BIASES) + " |")
    print("|---|" + "---|" * len(BIASES))
    for m in models:
        cells = []
        for bias in BIASES:
            bias_dir = RESULTS_DIR / bias
            n_resp = count_records(bias_dir / f"{m}{RESPONSES_SUFFIX}")
            n_eval = count_records(bias_dir / f"{m}{EVALUATED_SUFFIX}")
            resp_cell = str(n_resp) if n_resp else "-"
            eval_cell = str(n_eval) if n_eval else "-"
            cells.append(f"{resp_cell}/{eval_cell}")
        print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
