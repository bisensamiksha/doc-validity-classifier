# Experiments

One entry per run. Newest first. Every run must be reproducible from its config.

## Template

### EXP-NNN: Title (YYYY-MM-DD)

- Spec: docs/specs/NNN-...
- Config: configs/...
- Seed:
- Data version:
- Split: (by template / source)
- Result: precision (invalid) = , recall (invalid) = , other metrics
- Baseline comparison:
- Conclusion:

---

<!-- Add entries below -->

Note 2026-12-21 (spec 003): wording anonymised for the public repo (names, vendor, column and label words). Commands now use the `ai-doc-classifier` CLI. No number changed.


### EXP-004: type-classifier DiT as an evidence check, against the incumbent check (2026-12-19)

- Spec: docs/specs/001-evidence-model.md (analysis of the type classifier's saved predictions, no new training)
- Data: `data/type_classifier_predictions.csv` (340 test documents, from the type classifier's predictions file) joined to our label sheet. 55 not acceptable (47 informal, 3 handwritten, 5 forged), 285 real.
- Method: flag a document as not acceptable when DiT predicts `unknown` (7-class). Also use DiT's probability of `unknown` as a score. The incumbent check's evidence answer is the baseline. We did not tune anything.
- Result:
  - The type classifier's 7-class `unknown` rule finds 40/55 (73%) and wrongly flags 33/285 real documents (11.6%, range 8.4% to 15.8%).
  - The incumbent check's evidence answer finds 40/53 (75%) and wrongly flags 57/276 real documents (20.7%, range 16.3% to 25.8%). The incumbent check gave no answer for 11 of these 340 documents (329 answered).
  - The type classifier's `unknown` probability as a score: ROC-AUC 0.878. At the incumbent check's false-alarm rate (20.7%) it finds 46/55 (84%).
  - Forged documents in the test set (5 only): The type classifier's rule finds 3, the incumbent check 3, our forgery model 1.
  - Chain (the type classifier's rule, then our forgery score): finds the same 3 forged documents and flags 15 to 60 more real ones. No benefit.
- Caveats: only 55 positive documents, mostly informal (47). The type classifier's notebook says the test set was explored earlier, so it is a fixed comparison set and not a fresh validation.
- Conclusion: used as an evidence screen, the type classifier matches the incumbent check's recall with about half the false alarms. Our forgery model adds nothing on top.


### EXP-003: Autoencoder and Deep SAD on frozen DiT embeddings (2026-12-19)

- Spec: docs/specs/001-evidence-model.md (step 1c, recorded under Deviations)
- Config: configs/forgery.toml (seed 42, 5 folds by customer_id). Network settings are fixed in `src/ai_doc_classifier/forgery/anomaly.py` (hidden 128, latent 32, lr 1e-3, 40 epochs). We did not tune them.
- Seed: 42. One run only.
- Data version: same as EXP-001 (1,627 documents, 76 forged).
- Method: the autoencoder trains on real documents only and scores by reconstruction error. Deep SAD pulls real documents toward a centre and pushes the known forged ones away (eta = 1). "No forged" is the same network without the forged examples.
- Command: `uv run ai-doc-classifier forgery anomaly`
- Result (forged found of 76 at 5% and 21% false alarms):

| Run | ROC-AUC | PR-AUC | Found at 5% | Found at 21% |
|---|---|---|---|---|
| DiT / autoencoder | 0.535 (0.46-0.62) | 0.071 | 11 | 23 |
| DiT / Deep SAD | 0.602 (0.54-0.67) | 0.108 | 11 | 26 |
| DiT / Deep SAD, no forged | 0.526 (0.46-0.60) | 0.065 | 6 | 22 |
| tile DiT / autoencoder | 0.625 (0.57-0.68) | 0.064 | 4 | 26 |
| tile DiT / Deep SAD | 0.629 (0.56-0.69) | 0.088 | 5 | 30 |
| tile DiT / Deep SAD, no forged | 0.623 (0.56-0.68) | 0.069 | 6 | 26 |

- Baseline comparison: EXP-001 best was ROC-AUC 0.629 and 30/76 found at 21%. EXP-003 matches it and does not beat it.
- Conclusion: no gain in ROC-AUC. Showing the 76 forged documents to the network helps on the global embedding (0.526 to 0.602 ROC-AUC, 0.065 to 0.108 PR-AUC). On the tile embedding it changes little. The ranges overlap, so with one seed we cannot call this proof.


### EXP-002: Step 1b tile features, 5-fold grouped CV (2026-12-19)

- Spec: docs/specs/001-evidence-model.md (a variant of step 1: tile features)
- Config: configs/forgery.toml (seed 42, 5 folds by customer_id)
- Seed: 42 (also 43 and 44 for the best run)
- Data version: same as EXP-001 (1,627 documents, 76 forged).
- Why: in a visual check of 8 forged documents, 5 showed a pasted or stitched region. We tested if neighbour-to-neighbour jumps in sharpness, noise, compression error, brightness and contrast (64 px tiles, images scaled to 900 px wide) find those regions. We also embedded 450 px tiles with the frozen DiT.
- Command: `uv run ai-doc-classifier forgery tiles --stage forensic`, then `... tiles --stage dit`, then `uv run ai-doc-classifier forgery evaluate`
- Result (forged found of 76 at 5% and 21% false alarms):

| Run | ROC-AUC | PR-AUC | Found at 5% | Found at 21% |
|---|---|---|---|---|
| tiles / logreg | 0.535 (0.47-0.60) | 0.060 | 8 | 20 |
| tiles / hgb | 0.634 (0.57-0.69) | 0.066 | 3 | 27 |
| tiles + meta / hgb | 0.638 (0.58-0.69) | 0.068 | 3 | 26 |
| tile DiT / logreg | 0.600 (0.53-0.67) | 0.084 | 10 | 26 |
| tiles + tile DiT / logreg | 0.602 (0.54-0.67) | 0.083 | 11 | 26 |
| tiles + meta + DiT + tile DiT / logreg | 0.627 (0.56-0.69) | 0.101 | 12 | 27 |

- Best by PR-AUC, 3 fold seeds: ROC-AUC 0.627, 0.615, 0.614 (mean 0.619).
- Baseline comparison (5 forged and 283 real test documents): our best run finds 1/5 and flags 68/283 real. The incumbent check finds 3/5 and flags 60/283.
- Conclusion: no gain over EXP-001. Every run stays between 0.60 and 0.64 ROC-AUC. The seam hypothesis did not hold with these features. We do not beat the incumbent check.


### EXP-001: Step 1 simple models, 5-fold grouped CV (2026-12-19)

- Spec: docs/specs/001-evidence-model.md
- Config: configs/forgery.toml (seed 42, 5 folds by customer_id)
- Seed: 42 (also 43 and 44 for the best run)
- Data version: label sheet v1 (2026-12-11) and training folder (2026-12-18). 1,627 documents (76 forged, 1,551 real).
- Split: StratifiedGroupKFold by customer_id. Pooled out-of-fold scores.
- Command: `uv run ai-doc-classifier forgery features` then `uv run ai-doc-classifier forgery evaluate`
- Result (ROC-AUC, 95% range by customer bootstrap; chance = 0.5. Forged found of 76 at 5% and 21% false alarms):

| Run | ROC-AUC | PR-AUC | Found at 5% | Found at 21% |
|---|---|---|---|---|
| meta / logreg | 0.537 (0.45-0.61) | 0.073 | 6 | 18 |
| meta / hgb | 0.617 (0.54-0.68) | 0.068 | 5 | 26 |
| forensic / logreg | 0.540 (0.47-0.62) | 0.064 | 8 | 25 |
| forensic / hgb | 0.610 (0.55-0.67) | 0.063 | 5 | 20 |
| DiT frozen / logreg | 0.622 (0.55-0.69) | 0.080 | 6 | 26 |
| forensic + DiT / logreg | 0.629 (0.56-0.70) | 0.082 | 7 | 30 |

- Best run, 3 fold seeds: ROC-AUC 0.629, 0.630, 0.639 (mean 0.633). PR-AUC chance level is 0.047.
- Baseline comparison (5 forged and 283 real test documents that the incumbent check answered): our model at 21% false alarms finds 2/5 forged and flags 65/283 real. The incumbent check finds 3/5 and flags 60/283. The sample is too small to separate them.
- Conclusion: the signals are weak. Every run is only slightly above chance, and the metadata-only model scores as high as the others. We do not beat the incumbent check. Step 2 or a change of features is next.


## EXP-005: valid or invalid document (spec 002), 2026-12-20

- Spec: docs/specs/002-valid-invalid.md
- Config: configs/valid.toml (seed 42, 5 folds by customer_id)
- Data version: label sheet v3, downloaded 2026-12-20 15:38. Labels are the same as before (0 changes).
- Train: folder training_v2, 1,673 documents (410 invalid, 1,263 valid). Test: folder test_validation, 353 documents (58 invalid, 295 valid). Dropped: one HEIC file and two files with the same bytes and different labels.
- Commands: `uv run ai-doc-classifier manifest`, `features`, `evaluate`, then `finetune`, then `compare`.
- Frozen features, cross-validation ROC-AUC on training: meta/hgb 0.611, forensic/hgb 0.648, forensic/logreg 0.586, DiT/logreg 0.708 (C=0.1), forensic+DiT/logreg 0.710. Test ROC-AUC of DiT/logreg: 0.776.
- Fine-tuned DiT (last 4 blocks, weighted cross-entropy, AdamW, 8 epochs, early stop on fold 0): validation ROC-AUC 0.786 at epoch 6. Test ROC-AUC 0.854. About 8.5 minutes on the laptop.
- Comparison on the 339 test documents that the incumbent check answered (56 invalid, 283 valid):

| System | Accuracy | Balanced acc. | Invalid found | Valid flagged |
|---|---|---|---|---|
| The incumbent check | 77.9% | 0.760 (0.69-0.82) | 41/56 | 60/283 |
| Fine-tuned DiT, threshold with best balanced accuracy on validation | 75.2% | 0.766 (0.70-0.83) | 44/56 | 72/283 |
| Fine-tuned DiT, matched false-alarm rate (set on test scores) | n/a | n/a | 42/56 | 60/283 |
| Frozen DiT + logreg, best balanced accuracy | 64.6% | 0.688 (0.62-0.75) | 42/56 | 106/283 |
| Always valid | 83.5% | 0.500 | 0/56 | 0/283 |

- Matched false alarms: ours minus the incumbent check recall = +1.8 points (42 against 41 of 56), 95% range -13.8 to +18.0 (1,000 customer resamples, threshold re-matched in each resample). Correction 2026-12-20: an earlier version of this line said +2.6, which was the mean over the resamples, not the difference on the test set. This is a tie.
- On the 329 documents answered by the incumbent check and the type classifier: The type classifier's 7-class `unknown` rule finds 45/53 with 102/276 false alarms (balanced accuracy 0.740, ROC-AUC 0.876). Fine-tuned DiT ROC-AUC 0.866. The incumbent check balanced accuracy 0.774.
- Threshold note: the validation threshold for "same false alarms as the incumbent check" gave 30% false alarms on test (85/283). Thresholds from one validation fold do not transfer well.
- Forged documents in the test folder: 5. The incumbent check flags 3, our fine-tuned model flags 3.
- Conclusion: the fine-tuned DiT ties the incumbent check on balanced accuracy and at matched false alarms. We do not beat the incumbent check. Accuracy is lower than "always valid", so we report balanced accuracy and invalid-class recall. Frozen features are clearly worse (0.69).
- Not done: cross-validated fine-tuning (one validation fold only), several seeds for the fine-tune, hyperparameter search.
