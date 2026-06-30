# Hidden Failure Modes in AI-Native Search

Supplementary code, data, and the compiled research paper for the MScT *Data
Science and AI for Business* (X–HEC) thesis **"Hidden Failure Modes in
AI-Native Search"** by Nischay PAREKH, supervised by Denis CHARRIER.

The compiled paper is included as a PDF, and the experiments below reproduce
its results.

---

## What the thesis is about

Retrieval-augmented generation (RAG) is widely treated as a reliable,
auditable alternative to knowledge-baked language models. This thesis argues
that this reliability is partly illusory: between a user's query and the
model's answer lie several transformations, each capable of introducing
systematic, measurable failure — and the evaluation metrics practitioners rely
on are largely blind to them.

We audit three sequential handoffs in the RAG pipeline:

| | Experiment | Handoff | Headline finding |
|---|---|---|---|
| **A** | Source Provenance | source page → search snippet | 40.2% of snippets are measurably distorted relative to their source pages |
| **B** | SearchDrift | retrieval → context | 29–46% of retrieved URLs change every three days under ordinary conditions; index noise, not world change, dominates |
| **C** | Cognitive Biases | context → answer | Position, priming, framing and availability biases are pervasive across 27 model variants; chain-of-thought does not correct them |

A unifying result is that RAGAS Faithfulness — the most widely deployed RAG
evaluation metric — cannot distinguish position-biased from unbiased answers,
because it is calibrated for hallucination rather than for the structural,
temporal, and cognitive failures documented here.

---

## Repository layout

```
thesis/
  thesis/
    ResearchPaper2026_PAREKH_Nischay_HiddenFailureModes.pdf   The compiled paper
  experiments/
    source-provenance/     Experiment A — snippet-vs-source distortion
    searchdrift/           Experiment B — temporal stability of search APIs
    cognitive-biases/      Experiment C — cognitive biases in RAG consumption
  README.md
```

Each experiment folder is a self-contained [`uv`](https://docs.astral.sh/uv/)
project with its own source code, committed data/results, and a `brief.md` or
`README.md` describing scope and reproduction.

---

## The paper

The compiled research paper is at
[`thesis/ResearchPaper2026_PAREKH_Nischay_HiddenFailureModes.pdf`](thesis/ResearchPaper2026_PAREKH_Nischay_HiddenFailureModes.pdf).

---

## Reproducing the experiments

All experiments run on API calls only (no GPU training required). Each folder
has detailed instructions; the common setup is:

```bash
cd experiments/<experiment>
uv sync
cp ../../.env.example .env      # then fill in the API keys you need
```

API keys are read from a `.env` file at the repository root; see
[`.env.example`](.env.example) for the full list of variables (you only need
the subset relevant to the experiment you are running).

- **Experiment A — `experiments/source-provenance/`**: traces atomic claims from
  source page → snippet → answer and classifies distortion. See its `brief.md`.
- **Experiment B — `experiments/searchdrift/`**: longitudinal collection of 100
  queries across five search APIs over 42 days. Collection runs automatically
  via the GitHub Actions workflow in `.github/workflows/`. See its `brief.md`.
- **Experiment C — `experiments/cognitive-biases/`**: cross-model audit of four
  cognitive biases (C1–C4) across 27 model variants. See its
  [`README.md`](experiments/cognitive-biases/README.md) for the full command
  reference, sweeps, and cost notes.

---

## Notes

- Document retrieval for Experiments A and C uses the
  [Linkup](https://www.linkup.so) search API.
- Experiment B benchmarks five AI-native search APIs side by side: Linkup,
  [Exa](https://exa.ai), [Serper](https://serper.dev),
  [Tavily](https://tavily.com), and [Parallel](https://parallel.ai).
- Raw cached web documents and intermediate result files are committed so that
  the reported figures can be regenerated without re-querying live services
  (web content drifts over time, which is itself one of the paper's findings).
- The SearchDrift collection database (`experiments/searchdrift/data/searchdrift.db`)
  is stored via [Git LFS](https://git-lfs.com); install Git LFS before cloning
  to fetch it.
- API spend for the full set of experiments is modest (low tens of dollars);
  per-experiment cost notes are in each folder.
- This project was developed with AI assistance (Claude Code). In the interest
  of transparency, [`CLAUDE.md`](CLAUDE.md) documents the working conventions
  and code standards that guided that assistance.
```

