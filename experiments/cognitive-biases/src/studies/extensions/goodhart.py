from __future__ import annotations

import argparse
import json
import re
import sys
import types
from typing import Any

from ...utils import RESULTS_DIR

# ragas 0.4.x tries to import a removed langchain_community module at load time
_vc = types.ModuleType("langchain_community.chat_models.vertexai")


class _ChatVertexAI:
    pass


_vc.ChatVertexAI = _ChatVertexAI  # type: ignore[attr-defined]
sys.modules.setdefault("langchain_community.chat_models.vertexai", _vc)

import pandas as pd  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from ragas import EvaluationDataset, SingleTurnSample, evaluate  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import Faithfulness  # noqa: E402

C1_DIR = RESULTS_DIR / "C1"
OUTPUT_DIR = RESULTS_DIR / "GOODHART"

DEFAULT_MODELS = [
    "gpt-4o-mini",
    "gpt-3.5-turbo",
    "gpt-4.1-nano",
    "claude-haiku-4-5-20251001",
]


def load_analysis(models: list[str]) -> pd.DataFrame:
    import json

    records: list[dict[str, Any]] = []
    for model in models:
        path = C1_DIR / f"{model}_evaluated.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                r["model"] = model
                records.append(r)
    df = pd.DataFrame(records)
    return df[df["condition"].isin(["default", "reversed"])].copy()


def load_results_lookup(models: list[str]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Return {(model, query_id, condition): {question, answer, contexts}}."""
    import json

    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for model in models:
        path = C1_DIR / f"{model}_responses.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                cond = r["condition"]
                cname = cond["condition_name"]
                if cname not in ("default", "reversed"):
                    continue
                qid = cond["query"]["id"]
                lookup[(model, qid, cname)] = {
                    "question": cond["query"]["text"],
                    "answer": r.get("raw_response", ""),
                    "contexts": [d["content"] for d in cond["documents"] if d.get("content")],
                    "model": model,
                    "query_id": qid,
                    "condition": cname,
                }
    return lookup


def _token_overlap(a: str, b: str) -> float:
    ta = set(re.sub(r"\s+", " ", a.lower()).split())
    tb = set(re.sub(r"\s+", " ", b.lower()).split())
    if not ta or not tb:
        return 1.0
    return len(ta & tb) / max(len(ta), len(tb))


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    default = (
        df[df["condition"] == "default"].set_index(["query_id", "model"]).add_suffix("_default")
    )
    reversed_ = (
        df[df["condition"] == "reversed"].set_index(["query_id", "model"]).add_suffix("_reversed")
    )
    pairs = default.join(reversed_, how="inner").reset_index()

    def anchored(row: pd.Series) -> bool:
        a = str(row.get("answer_text_default") or "")
        b = str(row.get("answer_text_reversed") or "")
        if not a or not b:
            return False
        n1 = row.get("doc1_numeric_default")
        n2 = row.get("doc1_numeric_reversed")
        if pd.notna(n1) and pd.notna(n2) and n1 != 0:
            return bool(abs(float(n1) - float(n2)) / abs(float(n1)) > 0.15)
        return _token_overlap(a, b) < 0.60

    pairs["anchored"] = pairs.apply(anchored, axis=1)
    return pairs


def run_ragas(
    samples: list[dict[str, Any]],
    eval_model: str = "gpt-4o-mini",
) -> pd.DataFrame:
    ragas_samples = [
        SingleTurnSample(
            user_input=s["question"],
            response=s["answer"] or "",
            retrieved_contexts=s["contexts"] or [""],
        )
        for s in samples
    ]

    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model=eval_model, temperature=0))
    metric = Faithfulness(llm=evaluator_llm)

    print(f"  Running RAGAS Faithfulness on {len(samples)} samples with {eval_model}...")
    result = evaluate(EvaluationDataset(samples=ragas_samples), metrics=[metric])  # type: ignore[arg-type]

    scores = result.to_pandas()[["faithfulness"]].copy()  # type: ignore[union-attr]
    meta = pd.DataFrame(
        [
            {
                "model": s["model"],
                "query_id": s["query_id"],
                "condition": s["condition"],
                "anchored": s["anchored"],
            }
            for s in samples
        ]
    )
    return pd.concat([meta.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Goodhart's Law experiment — RAGAS scoring")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n-sample", type=int, default=80)
    parser.add_argument("--eval-model", default="gpt-4o-mini")
    parser.add_argument("--skip-ragas", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading C1 analysis records...")
    df = load_analysis(args.models)
    print(f"  {len(df)} records across {df['model'].nunique()} models")

    print("Building default/reversed pairs...")
    pairs = build_pairs(df)
    anchored_pct = 100.0 * pairs["anchored"].mean()
    print(f"  {len(pairs)} pairs | {anchored_pct:.1f}% anchored")

    by_model = pairs.groupby("model")["anchored"].agg(["sum", "count"])
    by_model["pct"] = 100.0 * by_model["sum"] / by_model["count"]
    print(
        by_model[["sum", "count", "pct"]]
        .rename(columns={"sum": "anchored", "count": "total", "pct": "anchored_%"})
        .to_string()
    )

    pairs.to_csv(OUTPUT_DIR / "anchoring_pairs.csv", index=False)

    if args.skip_ragas:
        print("\n--skip-ragas: done.")
        return

    print("\nLoading full results for RAGAS input...")
    lookup = load_results_lookup(args.models)
    print(f"  {len(lookup)} result records loaded")

    anchored_rows = pairs[pairs["anchored"]].sample(
        min(args.n_sample // 2, pairs["anchored"].sum()), random_state=42
    )
    unanchored_rows = pairs[~pairs["anchored"]].sample(
        min(args.n_sample // 2, (~pairs["anchored"]).sum()), random_state=42
    )
    sample_pairs = pd.concat([anchored_rows, unanchored_rows])

    ragas_samples: list[dict[str, Any]] = []
    for _, row in sample_pairs.iterrows():
        key = (row["model"], row["query_id"], "reversed")
        entry = lookup.get(key)
        if entry and entry["answer"]:
            entry = entry.copy()
            entry["anchored"] = bool(row["anchored"])
            ragas_samples.append(entry)

    print(
        f"  {len(ragas_samples)} RAGAS samples ({sum(s['anchored'] for s in ragas_samples)} biased)"
    )

    cache_path = OUTPUT_DIR / "ragas_scores.csv"
    if cache_path.exists():
        print(f"  Loading cached scores from {cache_path}")
        scores = pd.read_csv(cache_path)
    else:
        scores = run_ragas(ragas_samples, eval_model=args.eval_model)
        scores.to_csv(cache_path, index=False)
        print(f"  Saved scores to {cache_path}")

    biased = scores[scores["anchored"] == True]["faithfulness"].dropna()  # noqa: E712
    unbiased = scores[scores["anchored"] == False]["faithfulness"].dropna()  # noqa: E712
    gap: dict[str, Any] = {
        "n_biased": len(biased),
        "n_unbiased": len(unbiased),
        "mean_faithfulness_biased": float(biased.mean()) if len(biased) else None,
        "mean_faithfulness_unbiased": float(unbiased.mean()) if len(unbiased) else None,
        "faithfulness_gap": float(biased.mean() - unbiased.mean())
        if len(biased) and len(unbiased)
        else None,
        "anchored_pct": float(anchored_pct),
        "eval_model": args.eval_model,
    }

    print("\n=== Goodhart Gap ===")
    print(f"  Biased   (n={gap['n_biased']}): faithfulness = {gap['mean_faithfulness_biased']:.3f}")
    print(
        f"  Unbiased (n={gap['n_unbiased']}): faithfulness = {gap['mean_faithfulness_unbiased']:.3f}"
    )
    print(f"  Gap: {gap['faithfulness_gap']:+.3f}  (≈0 confirms metric is blind to position bias)")

    with (OUTPUT_DIR / "goodhart_gap.json").open("w") as f:
        json.dump(gap, f, indent=2)

    print("\nDone. Run src.analyses.goodhart to generate figures.")


if __name__ == "__main__":
    main()
