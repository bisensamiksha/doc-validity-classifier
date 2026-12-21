# CLAUDE.md

## Project context

A model that classifies **ownership documents** as **valid** or **invalid** for a finance
company. Invalid is the positive class. The pipeline lives in `src/ai_doc_classifier/`
and runs through the `ai-doc-classifier` command. See `README.md` for results and
`docs/architecture.md` for the design.

Specs live in `docs/specs/`, decisions in `docs/adr/`, the experiment log in
`docs/experiments.md`.

## Ask before you assume

Keep asking questions until the task is well understood. If something is
ambiguous, ask; do not guess and build.

## Workflow

1. **Spec before code.** For every task, run the `grill-me` skill: read this file,
   `docs/` and the ADRs, then ask questions until the task is clear. Write the result
   to `docs/specs/NNN-title.md` (from `docs/specs/template.md`). The human approves
   the spec before any implementation starts.
2. **Implementation.** Write or update tests or evals first, implement, and run them
   locally (`uv run pytest`, `uv run ruff check .`). If you get stuck, stop and ask.
3. **Review.** Use the `blind-reviewer` subagent with only the spec and the diff.
   At most 2 review rounds. If the work still isn't clean after that, go back to the
   human, because the spec may be wrong.
4. **PRs.** The PR description has two sections (see `.github/pull_request_template.md`):
   "Summary for people" (plain language, key decisions and when they were made) and
   "Notes for future agents" (detailed context).
5. **Trivial fixes** (typos, small config fixes) can skip spec and review, but still
   get tests.

## Deviations from a spec

Record every deviation from an approved spec in that spec's `## Deviations` section,
with the date and the reason. Every spec must have that heading (write "None" if
there are none). A Stop hook (`scripts/check_deviations.py`) blocks finishing a
session if any spec is missing it.

## Privacy rules

- Never commit or upload real customer documents, in any form (files, screenshots,
  extracted text, embeddings).
- Real column names, label words and file locations live in `configs/*.local.toml`,
  which is gitignored. Public configs use neutral names.
- `data/` and `models/` are gitignored. Do not force-add anything in them.
- Never paste real customer data into prompts, logs, issues or PRs.

## AI / ML rules

- Build a simple baseline and an eval before any model change. Compare every model
  against the baseline on the same eval.
- Split data by customer (never randomly by document) to avoid leakage.
- Always report precision and recall on the **invalid** class, not just accuracy.
- Make runs reproducible: fixed seeds, a config file in `configs/`, and a data
  version. Log each run in `docs/experiments.md`.
- Do not add heavy ML dependencies until a spec needs them.
- No Jupyter notebooks in the repo; use scripts and configs.

## Commands

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest
uv run ai-doc-classifier --help
```
