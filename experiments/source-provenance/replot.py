"""Regenerate Experiment A figures from cached traces (no API calls)."""

import json

from src import DATA_DIR
from src.provenance import (
    OUTPUT_DIR,
    aggregate_h1,
    aggregate_h2,
    plot_distortion_breakdown,
    plot_h1_by_source_type,
)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main() -> None:
    h1_traces = load_jsonl(DATA_DIR / "h1_traces.jsonl")
    h2_traces = load_jsonl(DATA_DIR / "h2_traces.jsonl")
    h1_stats = aggregate_h1(h1_traces)
    h2_stats = aggregate_h2(h2_traces)
    plot_distortion_breakdown(h1_stats, h2_stats, OUTPUT_DIR)
    plot_h1_by_source_type(h1_traces, OUTPUT_DIR)


if __name__ == "__main__":
    main()
