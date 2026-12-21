# Spec 003: Portfolio-grade package and documentation

- Status: Done
- Author: Samiksha Bisen, with Claude
- Created: 2026-12-21
- Approved: 2026-12-21 (by Samiksha Bisen, in chat)

## Read this first

This spec turns the working repo into a project that a recruiter can read and understand without running it.
The model results must not change.
We change the structure, the shared code, the command-line tool and the documents.
We add one command that saves a model and one command that scores a new image.
Branch `refactor-package` holds the work. It starts from branch `evidence-model-work`.
At the end, we publish one clean copy in a new public repo with one commit.
The old repo and its history stay private.

## Needs your attention

Critical:
- The new repo is public. It must hold no customer data, no company name and no vendor name.
  This includes images, file names, customer IDs, label sheets, per-document predictions and the Spanish label words.
- The old repo history holds course files and one customer file name. Do not make the old repo public.
  Build the public copy from a clean export and not from the old history.
- Run the privacy scan (see Tests and evals) before the first push to the new repo. A hit blocks the push.

Major:
- The package changes name from `evidence` to `ai_doc_classifier`. Every import changes. We prove with a regression check that the results stay the same.
- The new command needs a build backend in `pyproject.toml`. We use `uv_build`. It is a build tool and not a runtime dependency. You must say yes.
- You asked to remove individual names everywhere, also in approved specs and in the experiment log. Each edit goes into a `## Deviations` section with the date.
- The fine-tune may give small differences on repeat runs. We measure this before the refactor. Section "Definitions and decisions" gives the fallback.
- The model does not beat the incumbent check. The README must say this in plain words. A recruiter trusts a project that reports its limits.
- The guard blocks any push to a default branch. You must make the first push to the new repo yourself, or set another default branch.

## Glossary

- **Package:** a folder of Python code that `uv` installs. It has a name and a version.
- **CLI:** command-line interface. One command, `ai-doc-classifier`, with sub-commands.
- **Regression check:** run the old code and the new code with the same seed. Compare the numbers.
- **Smoke test:** a small test that runs a whole step on tiny fake arrays. It uses no document.
- **Manifest:** a table of all documents with label, customer and fold.
- **Incumbent check:** the large-language-model check that the finance company uses today.
- **Invalid class:** the positive class. We want to find invalid documents.
- **DiT:** Document Image Transformer. A vision model that reads document images.
- **ROC-AUC:** a score from 0.5 (chance) to 1.0 (perfect) for how well a model ranks invalid above valid.
- **Fold:** one part of the training data. Each fold keeps all documents of a customer together.

## Problem

The code works, but it is hard to show.
Commands need `PYTHONPATH=src`. The same DiT code exists in four files. Paths sit inside the code.
No command saves a model or scores one new image.
The repo still looks like coursework. It names a person, a company and a vendor.
A recruiter spends a few minutes on a repo. The repo must explain the problem, the method and the results in that time.

## Scope

In scope:
- Install the code as a package named `ai_doc_classifier`, with a `src` layout.
- One CLI: `ai-doc-classifier`. Sub-commands: `manifest`, `features`, `evaluate`, `finetune`, `compare`, `train`, `predict`.
  The forgery steps of spec 001 sit under `ai-doc-classifier forgery <step>`.
- One shared module for image loading, DiT embeddings and constants. Remove the copied code.
- Move paths and constants into config files. Use `logging` in place of `print`.
- `train`: fit frozen DiT plus logistic regression on the training documents. Save the model to `models/` (gitignored).
- `predict <image>`: print valid or invalid and a score.
- Add smoke tests for each step. Use tiny fake arrays.
- Write a README that explains the project without a run. It has the problem, the method, an architecture diagram, the results and the limits. It also has a guide to run the code on your own data.
- Remove individual, company and vendor names from code, configs, docs, charts and the experiment log.
- Build one clean public copy with one commit.
- Add a CI badge, a license file and a short contributing note.

Out of scope:
- New models or new experiments. No change to any result.
- A synthetic-data demo. You decided the README must be enough.
- A type checker, `pre-commit` and a task runner. Each needs a new dependency.
- Fine-tuned DiT in `predict`. The saved checkpoint is about 350 MB.
- A web app or an API.

## Definitions and decisions

Decisions from the grill-me session of 2026-12-21:

1. Regression check: re-run `manifest`, `features` and `evaluate` before and after the refactor. Compare the numbers.
2. CLI: `argparse` from the standard library. No new dependency.
3. `predict` uses frozen DiT plus logistic regression. Test ROC-AUC is 0.776. The model needs no GPU.
4. Name: `ai_doc_classifier`. The valid-or-invalid pipeline is the main code. The forgery code from spec 001 moves to `ai_doc_classifier.forgery`.
5. Names: remove individual names everywhere. Log each change to an approved spec under `## Deviations`.
6. Git: branch `refactor-package` from `evidence-model-work`. Use small commits.
7. Audience: recruiters. The repo is public. The company, its customers and the vendor stay anonymous.
8. No demo. No image goes into the repo. The README must stand alone.
9. Publish: a new public repo with one clean commit. Do not rewrite the old history.
10. Course material (notebooks, slides, notes, reflection, brief, rubric) leaves git. It stays on your laptop.

Fine-tune fallback: before the refactor, run one epoch twice with seed 42. If the two validation ROC-AUC values differ by more than 0.001, we cannot use this as a check.
Then we check the fine-tune with a code diff of the moved functions and with a smoke test.

Target layout:

```text
src/ai_doc_classifier/
  cli.py            argparse entry point
  config.py         load TOML, resolve paths
  common/           images.py, embeddings.py, constants.py
  metrics.py        recall at a false-alarm rate, bootstrap, balanced accuracy
  pipeline/         manifest.py, features.py, evaluate.py, finetune.py,
                    compare.py, train.py, predict.py
  forgery/          manifest.py, features.py, tiles.py, anomaly.py, evaluate.py
configs/            valid.toml, forgery.toml
tests/              unit tests and smoke tests
docs/               specs, adr, experiments.md, architecture.md, images/
```

## Acceptance criteria

- [x] `uv sync` then `uv run ai-doc-classifier --help` lists all sub-commands. The command needs no `PYTHONPATH`.
- [x] No file defines the DiT model name, the image re-encode step or the incumbent false-alarm rate twice.
- [x] `manifest` gives the same table as before: same rows, labels and folds.
- [x] `features` gives the same arrays as before. Maximum absolute difference is below 1e-5.
- [x] `evaluate` gives the same `results.csv` as before. Maximum absolute difference is below 1e-6.
- [x] `compare` gives the same table values as before. Only the row labels change.
- [x] The first fine-tune epoch matches the baseline within 0.001, or the fallback check in the decisions section passes.
- [x] `train` writes a model file. `predict` on a test image prints a label and a score. The score equals the score from `evaluate` for the same image.
- [x] Every sub-command has a smoke test on tiny fake arrays. No test reads `data/`.
- [x] `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest` all pass.
- [x] CI passes on the branch.
- [x] README has these sections in this order: one-sentence summary, problem, approach, architecture diagram, results with charts, limits, run it on your data, repo layout.
- [x] README states the invalid-class precision and recall next to every accuracy number.
- [x] README states in plain words that the model ties the incumbent check and does not beat it.
- [x] The privacy scan finds no hit in the public copy.
- [x] The public copy has one commit and no `data/`, `models/`, notebook, spreadsheet, or course file.
- [x] `docs/experiments.md` still lists EXP-001 to EXP-005 with the same numbers. Commands in it use the new CLI.
- [x] Every edit to an approved spec appears in that spec's `## Deviations` section with the date and the reason.

## Tests and evals

- Baseline capture (step 0, before any code change): save these files to a local folder outside git. They are the old `manifest.csv`, the feature arrays, `results.csv`, the compare table and the one-epoch fine-tune score.
- Regression check: after each moved module, run the matching step and compare with the saved baseline.
- Smoke tests: each step runs on 40 fake samples with 8 fake customers. They check shapes, no customer in two folds, and a saved model that loads.
- Privacy scan: a script searches the public copy for these items. They are the company name, the vendor name and customer ID values. They also include file names such as `\d{5,}_\d{5,}`, Spanish label words, `.xlsx` and `.ipynb` files, image files and any individual name.
  It exits with an error on one hit.
- Review: use the `blind-reviewer` subagent with this spec and the diff. At most 2 rounds.

## Plan of work

1. Capture the baseline.
2. Create branch `refactor-package`. Make the package skeleton and the CLI.
3. Move the shared code. Move the valid pipeline. Run the regression check.
4. Move the forgery code. Run the regression check.
5. Add `train`, `predict` and the smoke tests.
6. Move paths into configs. Switch to `logging`.
7. Rename people, company and vendor in code, configs, docs and charts. Update the Deviations sections.
8. Write the README and `docs/architecture.md` with the diagram.
9. Run the privacy scan. Build the public copy with one commit.
10. You create the new repo. You push the first commit.

## Open questions

- License: MIT or Apache-2.0? Recommendation: MIT. It is short and common.
- Disclosure of AI help: keep a short note in the README? Recommendation: yes. It is honest and recruiters expect it.
- `CLAUDE.md` and `.claude/` in the public repo? Recommendation: keep a trimmed `CLAUDE.md`. It shows your working method. Remove the course placeholders.
- Charts: the current PNG files show the vendor name. Recommendation: regenerate them from the results files with a script in `scripts/`.
- What name and contact line do you want on the public repo?
- Repo name for the new public repo?

## Deviations

- 2026-12-21: real column names, folder names and label words moved into gitignored `configs/*.local.toml`. The public configs use neutral names. The spec said "move paths and constants into config files". We went further because the Critical rule forbids company schema words in the public repo. `load_config` merges `<name>.local.toml` over the public file.
- 2026-12-21: the manifest columns changed from sheet names to neutral names (sheet names became neutral names). The manifest no longer keeps the unused extra columns of the sheet. The regression check compared the 17 columns that both versions have. All were identical.
- 2026-12-21: `joblib` is now listed as a dependency. It was already installed through scikit-learn. `train` and `predict` import it directly.
- 2026-12-21: `compare` also writes `compare_incumbent.csv` and `compare_typeclf.csv`. This lets the regression check and the charts read exact values. The numbers match the old printed tables.
- 2026-12-21: charts are SVG files drawn by `scripts/make_charts.py` with the standard library. The spec said "regenerate with a script". A plotting package would be a new dependency. Aggregate input tables are in `docs/results/`.
- 2026-12-21: `finetune` has an `--epochs` option and a `[finetune]` config section. The first-epoch check needs it. Two runs of the old code with seed 42 gave identical results (validation AUC 0.7187409621131784). The new code gave the same value and the same test scores (max difference 0.0).
- 2026-12-21: the privacy scan stays outside the repo (`.local/privacy_scan.py`, gitignored). It names the terms to hide, so it cannot be public.
- 2026-12-21: added `workers` to the configs so tests run feature extraction without extra processes.
- 2026-12-21: regression results, old code against new code, same seed. Valid pipeline: manifest identical on the 17 shared columns. `dit.npy` and `tabular.csv` maximum absolute difference 0.0. `results.csv` maximum absolute difference 0.0. `compare` tables identical in every value (both subsets). First fine-tune epoch: validation AUC 0.7187409621131784 in both old runs and in the new run, test scores maximum difference 0.0. `predict` against `evaluate` on 16 real test images: maximum difference 0.0.
- 2026-12-21: regression results for the forgery study. Manifest, `tabular_features.csv`, `tile_features.csv` and `results_step1.csv` are identical. All 18 out-of-fold score files are identical, including the autoencoder and Deep SAD runs. We reused the saved DiT embeddings. The valid pipeline check covers the shared embedding code.
- 2026-12-21: review round 1 (blind reviewer) found no blocking bug. We changed these items. Privacy test for `docs/results/` now checks every table. Smoke tests run one module-scoped fixture, so they do not depend on order. New tests call `cli.main` for `manifest`, `features`, `evaluate`, `train` and `predict`. The values `C`, the C grid, the forgery fold seeds and the anomaly epochs moved to the configs. `finetune` rejects `unfreeze_blocks` below 1. The README warns about loading pickle model files.
- 2026-12-21: three small behaviour changes. `make_model` raises `ValueError` for an unknown kind. The old code built boosted trees for any other name. `forgery tiles` raises `ValueError` for an unknown stage. The old code raised `SystemExit`. The type-classifier section of the config is optional. `compare` skips that comparison without it.
- 2026-12-21: not changed on purpose. The code defaults of `finetune` stay, and `configs/valid.toml` lists the same values. The CLI path `configs/valid.toml` is relative to the current folder. Run the command from the repo root. The `-q` flag goes before the sub-command.
- 2026-12-21: review round 2 (the last round) found no blocking bug. We fixed what it listed. `train` and `compare` now fail with a clear message if `train.c` is not in `evaluate.c_grid`, and they build the model name with `float(c)`. `anomaly.run` tests `epochs is None`. New tests check that a config value of `train.c` reaches the saved model, and that the code rejects a value outside the grid. New tests run `finetune`, `compare` and the forgery steps through `cli.main`.
- 2026-12-21: after the last code change we ran the old-versus-new check again. Valid `results.csv` maximum difference 0.0. Both `compare` tables unchanged. Forgery `results_step1.csv` and its out-of-fold files identical. A clean copy of the commit passed install with `uv sync --locked`, `ruff check`, `ruff format --check` and `pytest` (54 tests at that commit, 58 now). The hosted CI run waits for the first push of the public repo.
- 2026-12-21: published. The privacy scan found no hit in the public copy, which has one commit. The hosted CI run on the first push passed: install, lint, format check and tests. The scan could not search for the company name, because the name is not in any file we could read.
