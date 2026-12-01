# ModelDoctor — AI Error Analysis Lab

**Final technical report**  
**Report generated:** 2026-12-01 16:25  
**Project status:** Final locked test evaluation completed

---

## 1. Executive summary

ModelDoctor is an experimental hallucination-detection and error-analysis
pipeline developed using the HaluEval general-data benchmark.

The project investigates whether a traditional machine-learning classifier
can distinguish hallucinated from non-hallucinated responses using the user
query and model response as text inputs.

The work includes benchmark preparation, group-safe data splitting,
TF-IDF baselines, feature ablation, regularisation experiments, threshold
selection, probability calibration, bootstrap uncertainty analysis,
preliminary failure taxonomy and a final locked test evaluation.

The selected classifier is a balanced Logistic Regression model with
C = 0.1, using separate word-level and character-level TF-IDF representations
for the question and response.

The final test evaluation produced:

- PR-AUC: 0.3244
- ROC-AUC: 0.6920
- Hallucination precision: 0.3131
- Hallucination recall: 0.4685
- Hallucination F1: 0.3754
- Balanced accuracy: 0.6374

The results show useful ranking and detection capability, but also substantial
false-positive and false-negative errors. The classifier should be treated
as an experimental screening model, not a factuality verification system.

## 2. Problem statement

Large language models can generate responses containing unsupported,
incorrect, contradictory or fabricated information.

A binary hallucination classifier may help identify suspicious responses,
but a binary prediction alone does not explain why a response may be wrong.

ModelDoctor therefore explores two related questions:

1. How well can a lightweight text classifier identify responses labelled
   as hallucinations?
2. How can its errors be examined and categorised to understand its
   limitations?

The project does not claim that a text classifier can independently verify
the truth of arbitrary claims.

## 3. Dataset and benchmark construction

**Dataset:** HaluEval — general-data subset  
**Primary source file:** `general_data.json`  
**Total records:** 4,507  
**Positive records:** 815  
**Negative records:** 3,692  
**Positive prevalence:** 18.08%

The dataset contains user queries, model responses, binary hallucination
labels and hallucination-span annotations.

The model uses only the query and response as input features. Original
record IDs and hallucination spans are excluded from model inputs to avoid
label leakage.

### Dataset split

| Split | Records |
|---|---:|
| Training | 2,703 |
| Validation | 902 |
| Test | 902 |
| **Total** | **4,507** |

A stratified group-based splitting procedure was used. The split audit
reported 4,507 unique query groups, no repeated query groups and no
cross-split query leakage.

The test split was reserved for final evaluation and was not used for
model selection, calibration fitting or threshold selection.

## 4. Methodology

### 4.1 Baseline models

The initial benchmark compared:

- Majority-class baseline
- TF-IDF Logistic Regression
- TF-IDF Linear SVM

The majority baseline demonstrated why accuracy alone is insufficient
for this imbalanced classification task.

### 4.2 Feature experiments

The following feature configurations were investigated:

- Word-level TF-IDF
- Character-level TF-IDF
- Combined word and character features
- Separate query and response representations
- Question-only and response-only ablation
- Independent feature fusion

The ablation experiment indicated that the response text carried more
predictive information than the question alone on the validation split.

### 4.3 Regularisation and classifier comparison

Logistic Regression regularisation strengths were compared, along with
balanced and unbalanced class weighting.

The selected validation candidate was:

**Balanced Logistic Regression, C = 0.1**

Its validation PR-AUC was 0.4358 and its best validation F1 was 0.4668.

The selection was based primarily on validation PR-AUC, with F1 and
balanced accuracy used as supporting measures.

### 4.4 Probability calibration

Five-fold out-of-fold predictions were generated from the training split.
A sigmoid (Platt) calibration model was fitted using those training-only
predictions.

Calibration was evaluated on validation data before the final test run.

### 4.5 Threshold selection

The operating threshold was selected using training-only out-of-fold
predictions and a 200-resample bootstrap threshold-stability analysis.

The final locked threshold was:

**0.2272727**

The validation split was used to assess the selected configuration.
The test split was not used to select or adjust the threshold.

## 5. Final test evaluation

The locked model was evaluated once on the 902-record test split.

### Final metrics

| Metric | Final test |
|---|---:|
| Accuracy | 0.7528 |
| Balanced accuracy | 0.6374 |
| Precision | 0.3131 |
| Recall | 0.4685 |
| F1 | 0.3754 |
| Macro F1 | 0.6106 |
| PR-AUC | 0.3244 |
| ROC-AUC | 0.6920 |
| Brier score | 0.1239 |
| Log loss | 0.4047 |

### Confusion matrix

| | Predicted non-hallucination | Predicted hallucination |
|---|---:|---:|
| Actual non-hallucination | 612 | 147 |
| Actual hallucination | 76 | 67 |

The model detected 67 of 143
positive test records, while missing 76.

Of the responses flagged as hallucinations, 147
were labelled non-hallucinations.

### Bootstrap uncertainty

The test evaluation used 1000 valid bootstrap
resamples.

- PR-AUC 95% percentile interval:
  [0.2558,
   0.4101]
- F1 95% percentile interval:
  [0.3068,
   0.4370]

These intervals describe resampling uncertainty conditional on the fixed
test predictions and labels. They do not capture all training or model
selection uncertainty.

## 6. Final test error analysis

The final test audit identified:

| Error type | Count |
|---|---:|
| True negatives | 612 |
| True positives | 67 |
| False positives | 147 |
| False negatives | 76 |

### Probability-band analysis

The probability-band summary is saved separately in:

`results/final_test_evaluation/test_probability_band_summary.csv`

The error analysis shows that classification mistakes are not restricted
to records immediately around the decision threshold. Some false positives
receive comparatively high predicted probabilities.

This reinforces that a calibrated probability is an estimate learned from
the training distribution, not proof that an individual response is false.

### Manual review status

A worksheet containing up to 20 false positives and 20 false negatives
was created:

`results/final_test_evaluation/final_test_error_review_worksheet.csv`

**Human adjudication is not yet complete.**

The selected examples are intended for qualitative investigation. They
are error-selected examples, not a random sample of the test set, and
cannot be used to estimate the overall frequency of different failure
categories.

No human agreement statistic is claimed.

## 7. Preliminary failure taxonomy

A preliminary assistant-assisted review of 30 validation errors explored
categories including:

- Factual error
- Unsupported claim or inference
- Contradiction
- Numerical or statistical error
- Reasoning or logic error
- Instruction-following failure
- Formatting or truncation
- Creative-task mismatch
- Annotation noise or ambiguity
- Unverifiable claim

These labels are provisional suggestions, not completed independent
human adjudications. The original benchmark labels were preserved.

The preliminary review also indicated that some apparent classifier errors
may arise from ambiguity in the binary benchmark labels or from tasks where
creative invention is expected.

## 8. Limitations

1. **Dataset dependence:** Results are based on one benchmark subset and
   should not be assumed to generalise to all models, domains or languages.

2. **Label ambiguity:** The binary labels may not consistently distinguish
   factual errors, unsupported claims, task failures and creative outputs.

3. **Text-only evidence:** The classifier does not retrieve authoritative
   sources or independently verify claims against external evidence.

4. **False positives:** The final model flags a substantial number of
   benchmark-labelled non-hallucinations.

5. **False negatives:** More than half of the positive test examples are
   not detected at the locked operating threshold.

6. **Calibration dependence:** Probability estimates may change under
   distribution shift or different hallucination prevalence.

7. **Manual review limitations:** The preliminary review was assistant-
   assisted and does not constitute independent human adjudication.

8. **Uncertainty estimates:** Bootstrap intervals are conditional on the
   fixed predictions and do not account for the entire model-development
   process.

## 9. Reproducibility and saved artifacts

The project stores the benchmark, experiment outputs, selected model,
calibration artifacts, predictions, metrics and review worksheets under
the `ModelDoctor` directory.

Important final artifacts:

- `results/final_test_evaluation/final_test_metrics.json`
- `results/final_test_evaluation/final_test_predictions.csv`
- `results/final_test_evaluation/classification_report.csv`
- `results/final_test_evaluation/confusion_matrix.csv`
- `results/final_test_evaluation/evaluation_protocol.json`
- `results/final_test_evaluation/final_test_confusion_matrix.png`
- `results/final_test_evaluation/test_error_type_summary.csv`
- `results/final_test_evaluation/test_probability_band_summary.csv`
- `results/final_test_evaluation/final_test_error_review_worksheet.csv`
- `results/model_selection/complete_validation_leaderboard.csv`

## 10. Conclusion

ModelDoctor demonstrates a reproducible workflow for building and
evaluating a lightweight hallucination-detection classifier.

Its main contribution is not a claim of solving hallucination detection.
Rather, it demonstrates benchmark construction, leakage-aware splitting,
controlled feature experiments, model selection, probability calibration,
threshold stability analysis, held-out testing, uncertainty reporting
and structured error investigation.

The final results show that the selected model has some ability to
distinguish hallucinated from non-hallucinated responses, but its error
rates make human review and evidence-based verification important.

Future work should prioritise independent human adjudication, richer
evidence-based features, evaluation on additional datasets and analysis
of whether the detected errors are genuine factual hallucinations or
benchmark annotation ambiguities.

---

**Evaluation integrity statement:** The final test set was not used for
model fitting, calibration fitting, model selection or threshold tuning.
No model or threshold changes were made after final test evaluation.
