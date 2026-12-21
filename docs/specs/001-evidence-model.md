# Spec 001: Forgery detector (forged or real document)

- Status: Approved
- Author: Samiksha Bisen, with Claude
- Created: 2026-12-18
- Approved: 2026-12-18 (by Samiksha Bisen)

## Read this first

We build a model that looks at one business document image. The model gives one of two answers: forgery or real.
Forged means a person edited the image or an AI made it. Real means a formal, genuine document.
The company uses an LLM-based check for evidence today (the incumbent check). We compare our model with it where we can.
A separate model classifies the document type. That model is out of scope here.
Everything runs on the laptop (Apple M5, 16 GB memory). No Colab.
We have only 77 forged documents. So we use cross-validation and simple models first.

## Needs your attention

Critical:
- The images are real customer documents. Keep them in `data/`. Never commit, upload or paste them.
- Split every fold by `customer_id`. A customer must never appear in two folds.
- Check for shortcuts. Forged images may differ from real images in file format, size or metadata. A model could learn these traces and not the forgery. Step 0 shows these differences. Step 1 trains a metadata-only model for comparison.

Major:
- 77 forged documents is a small number. Every rate in the report shows its count. The report also shows a confidence range.
- The fixed test folder has only 5 forged documents. The comparison with the incumbent check uses these 5 documents. It cannot prove anything.
- The incumbent check tests for "acceptable evidence". Nobody asked the incumbent check to find forgeries. The comparison is a guide, not a fair contest.
- This spec adds heavy ML packages (torch, transformers). CLAUDE.md requires a spec to justify them. Your approval of this spec is that approval.
- We did not check the label source. The sheet names the column the human-label column, so we treat it as human ground truth.
- 399 documents are neither forged nor real (informal or handwritten). We leave them out. We also leave out 7 documents that have no reason in the reason column.

## Problem

The type classifier reads the document type. It cannot see if a document is genuine. A forged document can look like a perfect "named ticket". The company needs a check for genuineness.
We want a local model that finds forged documents. If it works, the company can run it before the classifier. Forged documents then stop early.

## Scope

In scope:
- Binary prediction from one image: forged or real.
- Grouped cross-validation on all labelled forged and real documents.
- A side comparison with the incumbent check on the test folder.
- Scripts in `src/`, a config in `configs/` and run logs in `docs/experiments.md`.

Out of scope:
- Detection of informal or handwritten documents. The type classifier's `unknown` class covers most of them.
- The connection to the type classifier. We decide this later.
- LayoutLMv3, OCR, business rules, Ollama vision models and the `needs_review` label.
- Synthetic forgeries. We add them only if the first results are weak.
- Production tests, deployment and a Colab notebook.

## Definitions and decisions

Glossary:
- **Forged:** the reason column says "digital manipulation" (70 documents) or "AI-generated" (7 documents). Total 77.
- **Real:** the reason column says "formal and real". Total 1,553.
- **Other:** all remaining documents (399). We do not use them.
- **Fold:** one part of the data. We hold it out while the model trains on the other parts.
- **Out-of-fold score:** the model score for a document that was in the held-out fold.
- **False alarm:** the model flags a real document as a forgery.
- **False-alarm rate:** false alarms divided by all real documents.
- **Recall:** forged documents found divided by all forged documents.
- **ROC-AUC:** one number from 0.5 (chance) to 1.0 (perfect). It shows how well the scores rank forged above real.
- **PR-AUC:** like ROC-AUC. It is more honest when one class is rare. The chance level equals the forged share (4.7%).
- **ELA:** error level analysis. It shows where an image has a different compression history.
- **DiT:** Document Image Transformer. We use `microsoft/dit-base-finetuned-rvlcdip`.

Decisions (2026-12-18):
- The target is 1 for forgery and 0 for real. The source is the reason column on the labels tab. The local copy is `data/labels.xlsx`.
- The data is 77 forged and 1,553 real documents. The validity column alone is not enough, because most FALSE rows are informal.
- Evaluation is 5-fold cross-validation, grouped by `customer_id`. We use `StratifiedGroupKFold` with seed 42.
- Images come from `data/images/training_v2_full/training_v2/` and `data/images/test_validation/`.
- We train simple models first: logistic regression and gradient boosting.
- We run on the laptop. We use the Apple GPU (MPS) with a CPU fallback.
- The type classifier's weights are an optional variant. We use them only if you download them.

## Acceptance criteria

- [ ] Step 0: one script builds `data/evidence/manifest.csv` with path, label, `customer_id` and fold. The script decodes every image and reports any file that fails.
- [ ] Step 0: the script prints counts for each class. It also prints file format, image size and file size for each class.
- [ ] Step 0: no `customer_id` appears in two folds. A test checks this.
- [ ] Step 1: three feature sets run in cross-validation. They are metadata only, forensic signals (ELA, JPEG tables, noise statistics) and frozen DiT embeddings. A fourth run combines the forensic signals and the DiT embeddings.
- [ ] Step 1: the report shows ROC-AUC, PR-AUC and recall at false-alarm rates of 5% and 21% for each run. 21% is the incumbent check's rate on real documents.
- [ ] Step 1: if the metadata-only model reaches a high ROC-AUC, we mark the result as a possible shortcut. We then test a version that removes those traces (for example, re-saving all images in one format).
- [ ] Step 2 (only if recall stays low): one fine-tuned DiT run in the same folds.
- [ ] The final model writes a score from 0 to 1 for every document.
- [ ] The side comparison table shows our model and the incumbent check on the same 5 forged and 296 real test documents.
- [ ] The report lists every forged document that the model misses. It groups them by reason.
- [ ] Each run has a row in `docs/experiments.md` with the seed, the config file and the data version.
- [ ] `docs/ai-use-log.md` has an entry for this work.
- [ ] `uv run pytest` and `uv run ruff check .` pass.

## Tests / evals

- Primary result: pooled out-of-fold scores on all 1,630 documents. Metrics: ROC-AUC, PR-AUC, recall at fixed false-alarm rates, and the number of forged documents found out of 77.
- Confidence range: bootstrap the documents by customer, 1,000 times.
- Baselines: always real (recall 0), a metadata-only model, and the incumbent check on the test folder.
- The incumbent check rows come from the comparison tab. The incumbent check answered 339 of 354 rows. We list the rows without an answer.
- Reference: on the test folder the incumbent check says FALSE for 3 of 5 forged documents and 60 of 283 real documents.
- Small tests with synthetic rows: the fold builder, the grouping check and the metric functions.
- Risk: results from 77 forged documents change a lot between seeds. We run the best setup with 3 seeds and report the spread.

## Open questions

- What does the course need as the final deliverable (code, notebook, report or slides)? The course name and deadline are unknown.
- Do we use the type classifier's weights? We test this only if you download `best_model` from its Drive folder.
- Does a human or an AI write the labels? The sheet does not say.
- What does "invalid" mean for the type classifier's ticket classes? We assume "wrong kind of ticket". The business owner must check this.

## Deviations

2026-12-18, step 0: the data has 1,627 documents (76 forged, 1,551 real). The spec says 1,630 (77 forged, 1,553 real).
- One real document in the test folder is a HEIC photo with a `.jpeg` name. Pillow cannot read it. We leave it out. We add no package for one file.
- Two rows have the same file bytes but different labels (one customer, one real and one digital manipulation). The labels cannot both be right. We drop both rows. This removes one forged and one real document.

2026-12-19, step 1c: we add two methods that the spec did not list. Step 1 and the tile variant did not beat chance by much. So we test an autoencoder and Deep SAD (semi-supervised anomaly detection) on the frozen DiT embeddings. They use the same folds and metrics. The reason is that we have many real documents and only 76 forged ones.

2026-12-20: the course asked for a notebook version of this code. CLAUDE.md says "no notebooks". The student asked for it, so we wrote one that repeats the code of `src/ai_doc_classifier/` in one file. It stays outside git. The scripts stay the source of truth. We ran the notebook once on the laptop, from top to bottom. The numbers match the scripts.

2026-12-20: two small differences from the spec. (1) The bootstrap uses 500 resamples in the scripts and 300 in the notebook. The spec says 1,000. (2) We did not run step 2 (fine-tune DiT). The spec makes step 2 depend on low recall. Recall stayed low, but we chose to stop, because 18 runs gave the same narrow result and the cause is the number of forged documents.
- 2026-12-20: The target changed from forged or real to valid or invalid. Spec 002 replaces the target. The forgery results stay as a finding. Reason: The team changed the project aim, and the invalid class has 411 training documents.
- 2026-12-21 (spec 003): we anonymised this document for the public repo. We replaced the names of people, the company's vendor and the sheet's column and label words with neutral terms. We updated commands and paths to the new package. No number and no decision changed.
