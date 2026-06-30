# Thesis Project — Claude Instructions

## What This Project Is
HEC Paris MSc Data Science for Business research paper (20 ECTS). Individual work, written in English. Must take the form of a dissertation — 40-50 pages body + 10-20 pages annexes. Combines academic rigor with professional application.

**Thesis topic:** "Hidden Failure Modes in AI-Native Search"
**Student:** Nischay, starting full-time at Linkup (search API for AI)
**Advisor:** Denis Charrier (Linkup CTO)

## Key Deadlines
- 24 April 2026: Submit final subject, table of contents, bibliography, and methodology
- 30 June 2026, 6pm: Submit research paper (no extensions)
- 1-15 July 2026: Oral examination (20 min presentation + 20 min Q&A)

---

## Project Structure

```
thesis/
  thesis-ideas.md                  ← Strategy overview (priorities, execution map, killed ideas)
  thesis/                          ← LaTeX manuscript (see LaTeX Writing Guide below)
    main.tex                       ← Master document (compile this)
    references.bib                 ← BibTeX bibliography
    chapters/                      ← One .tex file per chapter
    figures/                       ← Plots and images
  experiments/                     ← All active experiment code
    cognitive-biases/              ← Exp A: cognitive biases in RAG
    searchdrift/                   ← Exp C: search API temporal drift
    goodhart-law/                  ← Exp D: Goodhart's Law in RAG evaluation
    source-provenance/             ← Exp E: source provenance / hallucination
  PROGRESS.md                      ← MASTER TRACKER — update after every work session
  archive/                         ← Killed/inactive ideas (.gitignored)
```

## Rules for Working on This Project

### 1. Always Update PROGRESS.md
After completing ANY work — running experiments, writing sections, making decisions, changing plans — update `PROGRESS.md`:
- Check off completed items in the week-by-week plan
- Update the Dashboard table (status, progress %, next action)
- Log decisions in the Notes & Decisions Log with today's date
- Update cost tracking if API money was spent
- If a decision gate was reached, record the outcome

### 2. Keep Briefs Current — No Stale Info
When plans change for an idea, immediately update its `experiments/*/brief.md`:
- If scope changes → update the Scope section
- If new prior work is found → add to Key Prior Work table
- If the idea is killed or activated → update Status and Role at the top
- If results come in → update Definition of Done checkboxes
- **Delete or strike through outdated information rather than leaving it alongside new info.** No ambiguity — the brief should reflect the CURRENT plan, not a history of old plans.

### 3. Update This File When Strategy Changes
If the overall thesis direction changes (e.g., pivoting from A to D, dropping an idea, adding a new one):
- Update the thesis topic line above if needed
- Update the project structure tree if folders change
- Keep this file as the single source of truth for how the project works

### 4. Work Inside Idea Folders
Each idea's work products (code, data, drafts, figures) go inside its folder under `experiments/`:
```
experiments/cognitive-biases/
  brief.md            ← scope and plan
  src/                ← production code
  data/               ← raw and processed data
  results/            ← figures, tables
```
Create subfolders as needed when work begins on an idea. Don't mix work products across idea folders.

### 5. Use Subagents Per Idea
When working on a specific idea, use a dedicated subagent with the idea's brief as context. This keeps the work focused and prevents cross-contamination between ideas. The subagent should:
- Read the idea's `brief.md` first
- Work inside the idea's folder under `experiments/`
- Report results back, which then get logged in `PROGRESS.md`

### 6. Code Standards
All experiment code must be production-quality and reproducible.

**Tooling:**
- **Package manager:** `uv` (not pip). Use `uv init`, `uv add`, `uv run`.
- **Linting:** `ruff` for linting and formatting (replaces black, isort, flake8)
- **Type checking:** `mypy` with strict mode
- **Python version:** 3.12+

**Project setup per idea folder:**
```
experiments/cognitive-biases/
  pyproject.toml        ← uv project config, ruff + mypy settings
  src/
    __init__.py
    experiment.py       ← main experiment code
    analysis.py         ← analysis and plotting
    utils.py            ← shared helpers
  notebooks/
    01_run_experiments.ipynb    ← reproducible notebook (supplementary material)
    02_analysis.ipynb          ← figures and tables for paper
  data/
  results/
```

**Before committing any code:**
1. `uv run ruff check --fix .` — lint and auto-fix
2. `uv run ruff format .` — format
3. `uv run mypy src/` — type check
4. Actually run the code / notebook to verify it works end-to-end

**Notebook requirements (supplementary material):**
- Each idea produces a self-contained Jupyter notebook that reproduces the key results
- Notebook should be runnable by a reviewer: clear markdown cells explaining each step, all API keys via environment variables, expected runtime noted
- Include a "Quick Start" cell at the top: install deps, set env vars, expected cost
- Pin all dependency versions in `pyproject.toml`

**Do NOT write separate test files.** Instead, run the actual experiment code and verify outputs make sense. The notebook IS the verification — if it runs end-to-end and produces the expected figures/tables, the code works.

### 7. Constraints
- **Low compute only:** All experiments via API calls (Claude, GPT-4o). No GPU training.

---

## Document Requirements (HEC Paris)

### Structure (Required Order)
1. Title page (HEC template — logos, title, student name, supervisor, date, jury)
2. Executive summary
3. Preface and acknowledgements
4. Table of contents (one page; list of annexes at end)
5. Body of the paper (40-50 pages)
6. Bibliography (alphabetical by author)
7. Table of annexes
8. Annexes (10-20 pages)

### Formatting
- Font size: 12, line spacing: 1.5 max
- Footer/header: student name + "Data Science for Business - Research Paper - [Date]"
- File naming: `ResearchPaperYEAR_LASTNAME_FIRSTNAME_Title.pdf`
- Page numbering from title page through entire document

### Evaluation Criteria (/20)
- Behavior: quality, accuracy, timeliness (/2)
- Literature Review and Hypotheses: relevance, quality, valid hypotheses (/4)
- Method: relevance, implementation (/3)
- Findings and Recommendations: analytical ability, quality of results (/4)
- Delivery: style, format, readability, bibliography (/2)
- Oral presentation: clarity, ability to engage with jury (/5)

### Oral Examination
- 10-15 slides, 20 min presentation + 20 min Q&A
- NOT a summary — a synthesis: research question, hypotheses, methodology, main conclusions

### Writing Standards
- Full paragraphs, not bullet points in manuscript body
- Academic tone
- All citations must be real, verifiable papers with DOIs where available
- LaTeX format, 12pt, 1.5 spacing
- Plagiarism checked by software

### Research Methodology (Required Stages)
1. Formulation of the title question
2. Exploratory stage: collect theoretical and empirical information
3. Formulation of a research issue
4. Formulation of hypotheses (provisional responses to be confirmed/contradicted)
5. Methodology: documentary exploration, field research, data collection
6. Analysis and results: recommendations based on all sources gathered

---

## LaTeX Writing Guide

The thesis manuscript lives in `thesis/` and is compiled with `pdflatex`.

### Project Structure
```
thesis/
  main.tex              ← Master document (compile this)
  references.bib        ← BibTeX bibliography (ALL citations here)
  chapters/
    titlepage.tex       ← Title page
    executive_summary.tex
    preface.tex
    introduction.tex
    literature_review.tex
    methodology.tex
    experiment_a.tex    ← Chapter 4: Cognitive biases (A1, A2, A3)
    experiment_c.tex    ← Chapter 5: SearchDrift
    discussion.tex
    conclusion.tex
    annex_a.tex - annex_e.tex
  figures/              ← All plots/images (.pdf or .png)
```

### Compilation
```bash
cd thesis/
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
# Or use latexmk:
latexmk -pdf main.tex
```

**After every compile, copy the output to the submission filename:**
```bash
cp thesis/main.pdf thesis/ResearchPaper2026_PAREKH_Nischay_HiddenFailureModes.pdf
```
This must be done every time `main.tex` is compiled — the submission PDF must always be up to date.

### Writing Rules
1. **One chapter per file.** Each `chapters/*.tex` is `\input{}`'d from `main.tex`.
2. **No `\documentclass` in chapter files.** They are fragments, not standalone documents.
3. **All citations go in `references.bib`.** Use `\cite{key}` or `\citet{key}` / `\citep{key}` with natbib.
4. **Every cited paper must be VERIFIED as real.** No hallucinated references. Include DOI where available.
5. **Figures:** Save as PDF (vector) or high-res PNG in `figures/`. Reference with `\includegraphics{figures/filename}`.
6. **Cross-references:** Use `\label{sec:something}` and `\cref{sec:something}` (cleveref auto-capitalizes).
7. **Tables:** Use `booktabs` package (`\toprule`, `\midrule`, `\bottomrule`). No vertical lines.
8. **Full paragraphs only.** No bullet points in the manuscript body. Academic tone throughout.
9. **Linkup mention:** Refer to Linkup matter-of-factly as the search API used for retrieval infrastructure. Do NOT name-drop repeatedly or position as product placement. Example: "We use the Linkup search API for web document retrieval" (once in methodology), then "the search API" thereafter.

### Adding a New Citation
1. Find the paper. Verify it exists (search Google Scholar / Semantic Scholar).
2. Get the BibTeX entry (Google Scholar → Cite → BibTeX, or from the publisher).
3. Add to `references.bib` with a descriptive key like `liu2024lost`.
4. Use `\cite{liu2024lost}` in the text.
5. Recompile with `bibtex main` between `pdflatex` runs.

### Before Submitting
1. Compile twice to resolve cross-references: `pdflatex && bibtex && pdflatex && pdflatex`
2. Check for `??` in the PDF (unresolved references)
3. Check bibliography renders correctly
4. Rename output: `ResearchPaper2026_LASTNAME_FIRSTNAME_HiddenFailureModes.pdf`
