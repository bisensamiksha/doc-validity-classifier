# Architecture

This page explains how the code is organised and why. For results, see the
[README](../README.md). For the dated decisions behind each choice, see `docs/specs/` and
`docs/experiments.md`.

## Data flow

Each step reads files written by the step before it and writes plain files in the output
folder from the config (`[output] dir`). Any step can run again on its own.

```mermaid
flowchart TD
    cfg[/"configs/valid.toml<br/>+ optional valid.local.toml"/]
    sheet[(label workbook)] --> manifest
    imgs[(images)] --> manifest
    cfg -.-> manifest
    manifest["manifest<br/>→ manifest.csv"] --> features["features<br/>→ tabular.csv, dit.npy"]
    features --> evaluate["evaluate<br/>→ results.csv, test_bundle.pkl"]
    manifest --> finetune["finetune<br/>→ ft_scores.npz"]
    evaluate --> compare["compare<br/>→ compare_*.csv"]
    finetune --> compare
    features --> train["train<br/>→ models/dit_logreg.joblib"]
    train --> predict["predict<br/>(image) → label, score"]
```

| Step | Reads | Writes |
|---|---|---|
| `manifest` | label workbook, image folders | `manifest.csv`: one row per document with label, customer, split, fold, file hash |
| `features` | `manifest.csv`, images | `tabular.csv` (file metadata and forensic statistics), `dit.npy` (768 numbers per image) |
| `evaluate` | `manifest.csv`, features, test sheet | `results.csv` (cross-validated and test ROC-AUC, two thresholds per model), `test_bundle.pkl` (test scores) |
| `finetune` | `manifest.csv`, images | `ft_scores.npz` (validation and test scores of the best epoch) |
| `compare` | `test_bundle.pkl`, `ft_scores.npz` | `compare_incumbent.csv`, `compare_typeclf.csv` |
| `train` | `manifest.csv`, `dit.npy` | `models/dit_logreg.joblib` (model, thresholds, metadata) |
| `predict` | the saved model, images | one line per image on stdout |

## Package layout

```text
src/ai_doc_classifier/
  cli.py            argparse entry point, one sub-command per step
  config.py         load a TOML config; a *.local.toml file overrides single values
  metrics.py        recall at a false-alarm rate, thresholds, flag metrics, customer bootstrap
  features.py       file-metadata and forensic features for one image
  common/           code that more than one step needs
    constants.py      DiT model id, the incumbent's false-alarm rate (defined once)
    images.py         load, JPEG round trip, file inspection
    embeddings.py     frozen DiT loader and pooled embeddings
    extract.py        compute and cache both feature tables
    folds.py          customer-grouped folds, duplicate handling
    models.py         the two classifiers and out-of-fold scoring
  pipeline/         valid or invalid: manifest, features, evaluate, finetune,
                    compare, train, predict
  forgery/          the forgery study (a negative finding), same layout
```

`pipeline/` and `forgery/` share `common/` and `metrics.py`. Nothing in `common/` imports
from either of them.

## Design decisions

**Invalid is the positive class.** The business cost sits on missed invalid documents, so
precision and recall on that class come first. Accuracy is reported but never used alone,
because "always valid" scores 83.5% on the test set.

**Split by customer.** `StratifiedGroupKFold` with `customer_id` as the group. One customer
often submits several similar documents. A random split would put near-copies in train and
validation and inflate every score. `check_no_group_overlap` raises if a customer ever appears
in two folds, and a test covers it.

**Test documents never set a threshold.** Thresholds come from out-of-fold scores on training
documents (frozen models) or from the validation fold (fine-tune). One result row sets the
threshold on test scores on purpose, to compare with the incumbent at equal false alarms. The
README says so wherever that row appears.

**Leakage checks in the manifest.** Training copies of test files (same SHA-1) are dropped.
The same file with two labels is dropped from both sides. Customers who appear in both splits
are flagged, and `evaluate` reports a `clean` variant that excludes their training documents.

**Frozen features before fine-tuning.** Every model is compared with simple baselines on the
same folds: file metadata, forensic statistics, frozen DiT. Fine-tuning is justified only
because it clearly beats the frozen features (ROC-AUC 0.856 against 0.774).

**Uncertainty on every comparison.** Ranges come from a bootstrap that resamples whole
customers, not documents, so related documents do not shrink the range.

**Private schema stays out of the repo.** Public configs use neutral column names. Real names
and paths live in `configs/*.local.toml`, which is gitignored. `load_config` merges it over the
public file. The code never contains a real column name or label word.

**One definition per fact.** The DiT model id, the image re-encode step and the incumbent's
false-alarm rate each have one definition in `common/`. Earlier code copied them into four
files.

## Reproducibility

- Seeds are fixed in the config (`seed = 42`) and passed to every random operation.
- Each run is logged in `docs/experiments.md` with its config, seed and data version.
- The refactor from scripts to this package was checked by re-running `manifest`, `features`
  and `evaluate` and comparing against saved outputs: identical manifest, identical
  embeddings and features (max difference 0), identical `results.csv`.
- Fine-tuning on a laptop GPU can differ slightly between runs. Two runs of one epoch with
  seed 42 gave the same loss and validation AUC to three decimals.

## Testing

| Layer | What it checks |
|---|---|
| Unit tests | metrics and thresholds, folds, leakage rules, feature extraction, tile features, anomaly detectors, config merge, CLI parsing |
| Smoke tests | every command end to end on 40 to 50 tiny fake documents drawn at test time. The DiT is replaced by simple pixel statistics. A tiny random Beit model covers `finetune` |
| Consistency test | `predict` returns the same score as `evaluate` for the same image |

No test reads `data/`. CI runs lint, the format check and the tests on every pull request and every push to the main branch.

## Extending

- **New feature set:** add a function to `features.py`, include it in `common/extract.py`, add a
  run to `RUNS` in `pipeline/evaluate.py`.
- **New baseline system in `compare`:** add a flag column in `build_test_table` and a row in
  `pipeline/compare.py`.
- **New data source:** map its column names in `configs/valid.local.toml`.

## Known limits of the code

- `predict` uses frozen DiT plus logistic regression. The fine-tuned checkpoint is not served
  (it is about 350 MB).
- `finetune` trains on one fold split with one seed. It does not cross-validate.
- Features run on one machine. There is no job queue or experiment tracker. `docs/experiments.md`
  plays that role.
