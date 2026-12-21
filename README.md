# ai-doc-classifier

[![CI](https://github.com/bisensamiksha/doc-validity-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/bisensamiksha/doc-validity-classifier/actions/workflows/ci.yml)

**A document-image classifier that decides if an ownership document is valid evidence.**
It fine-tunes a Document Image Transformer (DiT) on real customer documents from a finance
company and compares it, on a held-out test set and with confidence ranges, against the
LLM-based check the company uses today.

**Result in one line:** the fine-tuned model **ties** the incumbent check. It does not beat it.
At the same false-alarm count it finds 42 of 56 invalid test documents, and the incumbent finds 41
(difference +1.8 points, 95% range -13.8 to +18.0). The repo shows how that conclusion was reached
and why it can be trusted.

> The documents and labels are private customer data and are not in this repo. Everything below
> is aggregate results. See [Run it on your own data](#run-it-on-your-own-data).

## Problem

A finance company asks customers for a document that proves they own a business. A person decides
if the document is **valid** evidence or **invalid**. Today an LLM-based check (the *incumbent
check*) screens documents first. The question: can a small local vision model do as well?

- **Input:** one image of a document.
- **Output:** valid or invalid, plus a score.
- **Positive class:** *invalid*. Missing an invalid document costs more than a false alarm, so every
  accuracy number in this repo comes with precision and recall on the invalid class.
- **Why it is hard:** 77% of the rejected documents are informal papers (napkins, chat
  screenshots, loose paper), not forgeries. Invalid documents are 23% of the data. On the test set
  a model that always says "valid" scores 83.5% accuracy and is useless.

## Approach

1. **Manifest.** One row per document: label, customer, split. Duplicate files with conflicting
   labels and training copies of test files are removed.
2. **Customer-grouped folds.** Documents of one customer never sit in two folds
   (`StratifiedGroupKFold`). A test checks this. Random splits would leak customers and inflate scores.
3. **Features.** File metadata, forensic statistics (error level analysis, noise residuals) and
   embeddings from the frozen DiT (`microsoft/dit-base-finetuned-rvlcdip`).
4. **Baselines first.** Simple models (logistic regression, gradient boosting) on each feature set,
   5-fold cross-validation, then scoring on the untouched test set.
5. **Fine-tune.** Train the last 4 DiT blocks and a new head with weighted cross-entropy and early
   stopping on one validation fold. Test documents never set a threshold.
6. **Compare.** Same documents, same metrics, bootstrap ranges that resample whole customers.

## Architecture

```mermaid
flowchart LR
    subgraph inputs [Private inputs, not in the repo]
        S[(Label sheet)]
        I[(Document images)]
    end
    S --> M
    I --> M
    M["manifest<br/>labels, customer-grouped folds"] --> F["features<br/>metadata, forensic, frozen DiT"]
    F --> E["evaluate<br/>5-fold CV + test scores"]
    M --> FT["finetune<br/>last 4 DiT blocks"]
    E --> C["compare<br/>vs incumbent check"]
    FT --> C
    F --> T["train<br/>frozen DiT + logistic regression"]
    T --> P["predict<br/>image to valid / invalid + score"]
```

One command, `ai-doc-classifier`, runs every step. Each step reads one TOML config and writes
plain files, so any step can be re-run alone. Details: [`docs/architecture.md`](docs/architecture.md).

## Results

Test set: 353 documents from folders never used in training. The incumbent check answered 339 of
them (56 invalid, 283 valid). All systems are compared on these 339.

| System | Invalid found | Valid wrongly flagged | Precision (invalid) | Balanced accuracy (95% range) |
|---|---|---|---|---|
| Incumbent check | 41 / 56 (73%) | 60 / 283 (21%) | 0.41 | 0.760 (0.69–0.82) |
| **Fine-tuned DiT**, balanced threshold | 44 / 56 (79%) | 72 / 283 (25%) | 0.38 | 0.766 (0.70–0.83) |
| Fine-tuned DiT, threshold for the incumbent's false alarms* | 47 / 56 (84%) | 85 / 283 (30%) | 0.36 | 0.769 |
| Frozen DiT + logistic regression | 42 / 56 (75%) | 106 / 283 (37%) | 0.28 | 0.688 (0.62–0.75) |
| Always "valid" | 0 / 56 | 0 / 283 | n/a | 0.500 |

\*The threshold came from one validation fold and gave 30% false alarms on test instead of 21%.
Thresholds from a single fold did not transfer well. Setting it on the test scores to match the
incumbent's 60 false alarms gives **42 / 56 against 41 / 56**: a tie within noise.

![Invalid documents found and false alarms, by system](docs/images/vs_incumbent.svg)

ROC-AUC on the same documents: fine-tuned DiT 0.856, frozen DiT + logistic regression 0.774.

![ROC-AUC of models on frozen features](docs/images/frozen_features.svg)

**What the numbers say**

- The fine-tuned model reaches the incumbent's level of balanced accuracy and finds slightly more
  invalid documents, but also raises more false alarms. The 95% ranges overlap completely.
- Accuracy alone misleads: "always valid" has the highest accuracy (83.5%) and finds nothing.
- Fine-tuning matters. Frozen features reach 0.774 ROC-AUC, fine-tuned reaches 0.856.
- A separate document-type classifier, used only through its "unknown" class, is a strong cheap
  baseline for informal papers (ROC-AUC 0.876 on 329 documents), which fits the finding that most
  invalid documents are informal.

### Forgery study (a negative result)

Before the valid/invalid target, I tested whether forged documents (digitally edited or AI-made)
can be detected. With only 76 forged documents, every approach stayed close to chance.

![Forgery study ROC-AUC](docs/images/forgery_study.svg)

A model on file metadata alone (0.617) scored almost as high as the best image model (0.63). That is a warning for
**shortcut learning**: the model can read file traces and not the forgery. I stopped there and
changed the target instead of tuning further. Full log: [`docs/experiments.md`](docs/experiments.md).

## Limits

- **No win over the incumbent.** The honest summary is a tie.
- **Small test set.** 56 invalid documents. The range on any difference is wide.
- **One seed and one validation fold for the fine-tune.** No cross-validated fine-tuning, no
  hyperparameter search. These were out of scope.
- **Label source not audited.** Human labels are treated as ground truth.
- **Customer overlap.** 68 customers appear in both train and test. Results are also reported
  without their training documents (`clean` rows in `results.csv`).
- **Most invalid documents are informal papers.** The model should not be sold as a forgery detector.

## Run it on your own data

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check . && uv run ruff format --check .   # lint
uv run pytest                                          # tests, no data needed
uv run ai-doc-classifier --help
```

**Inputs** (everything under `data/`, which is gitignored):

| Input | Format |
|---|---|
| Label workbook | `.xlsx` with a train sheet (`file`, `folder`, `customer_id`, `document_id`, `is_valid`) and a test sheet (`file`, `customer_id`, `incumbent_is_valid`) |
| Images | two folders, one per `folder` value, named after the `file` column |
| Optional | CSV of a type classifier's predictions, for a second baseline |

Column names and paths live in [`configs/valid.toml`](configs/valid.toml). To use other names,
copy the keys you change into `configs/valid.local.toml`. It overrides single values and is gitignored.

**Run order**

```bash
uv run ai-doc-classifier manifest    # labels, customers, split, folds
uv run ai-doc-classifier features    # tabular features and frozen DiT embeddings
uv run ai-doc-classifier evaluate    # cross-validation and test scores
uv run ai-doc-classifier finetune    # fine-tune (about 9 minutes on an Apple M-series laptop)
uv run ai-doc-classifier compare     # tables against the incumbent check
uv run ai-doc-classifier train       # fit and save models/dit_logreg.joblib
uv run ai-doc-classifier predict path/to/document.jpg
```

`predict` prints one line per image: the label, the score (the model's probability that the
document is invalid), the threshold used, and the file.

```text
<valid|invalid> score=<0..1> threshold=<0..1>  <path>
```

The saved model is a pickle file. Load only model files that you trained yourself.
`--threshold match_incumbent` uses the threshold that matches the incumbent's false-alarm rate.
The forgery study runs as `ai-doc-classifier forgery <manifest|features|tiles|evaluate|anomaly>`.

## Repository layout

| Path | Content |
|---|---|
| `src/ai_doc_classifier/` | Package: `pipeline/` (valid or invalid), `forgery/` (negative study), `common/` (shared code), `cli.py` |
| `configs/` | One TOML per experiment: seed, folds, data version, hyperparameters |
| `tests/` | Unit tests and end-to-end smoke tests on tiny fake images (no real data) |
| `docs/specs/` | Approved specs, written before the code, with a Deviations section each |
| `docs/experiments.md` | Every run: config, seed, data version, result, conclusion |
| `docs/architecture.md` | Design, data flow, decisions |
| `docs/results/`, `docs/images/` | Aggregate result tables and the charts drawn from them |
| `scripts/` | `make_charts.py` (SVG charts from the tables), `check_deviations.py` |

## How this was built

Spec first, tests next, then code, with a blind review of the diff against the spec. Every
decision and deviation is dated in `docs/`. An AI assistant (Claude) helped with specs, code and
review. I chose the problem, approved every spec and checked the results.

## License

MIT. See [LICENSE](LICENSE).
