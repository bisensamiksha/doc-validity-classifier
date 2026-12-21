# Spec 002: Evidence model (valid or invalid document)

- Status: Approved
- Author: Samiksha Bisen, with Claude
- Created: 2026-12-20
- Approved: 2026-12-20 (by Samiksha Bisen, in chat)

## Read this first

Spec 002 replaces the target of spec 001. The new target is the human label the validity label.
TRUE means the document is valid. FALSE means the document is invalid.
Invalid is the positive class. We want to find invalid documents.
We train on the training sheet, folder `training_v2`. We test on the 354 documents of folder `test_validation`.
The test sheet holds the incumbent check's answers for the same 354 documents. We compare our models with the incumbent check on them.
The type classifier gives a second comparison. Its `unknown` probability is a score for invalid.
Everything runs on the laptop. The forgery work of spec 001 stays as a finding.

## Needs your attention

Critical:
- The images are real customer documents. Keep them in `data/`. Never commit, upload or paste them.
- The training sheet also lists the 354 test documents. Remove them from training. A test document in training makes every score too high.
- 68 customers have documents in both folders. Their training documents may leak into the test. We report the test result with and without these customers in training.

Major:
- 77% of the invalid documents are informal papers. The type classifier already finds these. Do not claim that our model finds forgeries.
- The incumbent check answered 339 of the 354 test documents. We compare on those 339.
- We set every threshold on training data only. The test documents never set a threshold.
- We did not check the label source. We treat the human label as ground truth.

## Problem

The company needs a check that says if a document is acceptable evidence. The incumbent check does this today. We test if a local model can match or beat the incumbent check.

## Scope

In scope:
- Binary prediction from one image: valid or invalid.
- Frozen features and simple models. No fine-tuning of DiT in this spec.
- A comparison table with the incumbent check and with the type classifier.

Out of scope:
- Finding forgeries (spec 001).
- Any real customer image outside `data/`.

## Definitions and decisions

- Invalid = 1 (the validity label is FALSE). Valid = 0.
- Training set = training sheet, folder `training_v2`. Test set = folder `test_validation`.
- Folds: 5 folds, grouped by `customer_id`, stratified by label, seed 42.
- Feature sets: metadata, forensic, frozen DiT, and the join of forensic and DiT.
- Models: logistic regression and gradient boosting, as in spec 001. Choose C of the logistic regression from 0.1 and 1 on training folds only.
- Threshold A: the score that gives the same false-alarm rate on training folds as the incumbent check has on test (21%).
- Threshold B: the score with the best balanced accuracy on training folds.
- Metrics: accuracy, macro F1, balanced accuracy, precision and recall of the invalid class, ROC-AUC. A 95% range comes from a bootstrap over customers.

## Acceptance criteria

1. The manifest has no test document in training, and no customer in two folds.
2. Every model has a cross-validation result and a test result.
3. The report has one table: our best model, the incumbent check and the type classifier on the same documents.
4. The report says if we beat the incumbent check, with counts and ranges.
5. `uv run pytest` and `uv run ruff check .` pass.

## Tests / evals

- Unit tests for the manifest split and for the threshold rules.
- The comparison table on the 339 documents that the incumbent check answered.

## Open questions

None.

## Deviations

- 2026-12-21 (spec 003): we anonymised this document for the public repo. We replaced the names of people, the company's vendor and the sheet's column and label words with neutral terms. We updated commands and paths to the new package. No number and no decision changed.
