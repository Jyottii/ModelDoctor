# ModelDoctor — AI Error Analysis Lab

**An experimental machine-learning pipeline for hallucination detection,
model evaluation, calibration, and systematic error analysis.**

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Scikit--learn](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow)
![Evaluation](https://img.shields.io/badge/Test-Locked-success)

---

## Overview

Large language models can generate responses containing fabricated,
unsupported, contradictory, or incorrect information.

ModelDoctor explores how machine-learning techniques can identify
potential hallucinations in model-generated responses and how systematic
error analysis can help explain classifier behaviour.

The project goes beyond training a binary classifier. It includes:

- Benchmark preparation and leakage-aware data splitting
- TF-IDF baseline comparisons
- Word and character feature experiments
- Query/response feature ablation
- Logistic Regression regularisation experiments
- Probability calibration using out-of-fold predictions
- Threshold stability analysis
- Bootstrap-based metric uncertainty
- False-positive and false-negative analysis
- A structured failure taxonomy and manual-review workflow

**Important:** ModelDoctor is an experimental screening system. It does
not independently establish whether a statement is factually true.

## Problem being investigated

Can a lightweight text-classification pipeline identify hallucination-
labelled responses from their associated user queries and responses?

A second question is equally important:

What kinds of errors does the classifier make, and what do those errors
reveal about the limitations of binary hallucination benchmarks?

## Architecture

```mermaid
flowchart TD
    A["HaluEval General Dataset"] --> B["Data Inspection and Cleaning"]
    B --> C["Group-Safe Train / Validation / Test Split"]
    C --> D["TF-IDF Feature Engineering"]
    D --> E["Baseline and Ablation Experiments"]
    E --> F["Regularisation and Model Selection"]
    F --> G["Out-of-Fold Probability Calibration"]
    G --> H["Training-Only Threshold Stability"]
    H --> I["Locked Test Evaluation"]
    I --> J["Error and Probability Analysis"]
    J --> K["Technical Report and Review Worksheet"]
```

## Dataset

**Dataset:** HaluEval — General Data

| Property | Value |
|---|---:|
| Total records | 4,507 |
| Non-hallucination records | 3,692 |
| Hallucination records | 815 |
| Positive prevalence | 18.08% |

The primary benchmark uses the query and generated response as model
inputs. Original IDs and hallucination-span annotations are excluded
from the feature representation.

### Data splitting

| Split | Records |
|---|---:|
| Training | 2,703 |
| Validation | 902 |
| Test | 902 |

A stratified group-based split was used. The split audit found no
cross-split query leakage.

The test set was reserved for final evaluation and was not used for
model fitting, calibration fitting, model selection, or threshold tuning.

## Experiments

The project investigated several feature and model configurations:

| Experiment | Purpose |
|---|---|
| Baseline models | Majority, Logistic Regression and Linear SVM |
| Word + character TF-IDF | Compare lexical and character-level features |
| Separate query/response features | Preserve information from each text field |
| Feature ablation | Compare question-only, response-only and combined inputs |
| Regularisation | Evaluate Logistic Regression strengths and class weighting |
| Calibration | Fit sigmoid calibration using training-only OOF predictions |
| Threshold stability | Examine operating-threshold variation using resampling |
| Final test evaluation | Evaluate the locked model on held-out records |

### Selected model

- Classifier: Logistic Regression
- Class weighting: Balanced
- Regularisation parameter: C = 0.1
- Features: Separate word and character TF-IDF representations for query
  and response
- Calibration: Platt scaling using training-only out-of-fold predictions
- Locked threshold: 0.2272727

## Final test results

The locked model was evaluated on 902 previously unseen test records.

| Metric | Test result |
|---|---:|
| Accuracy | 0.7528 |
| Balanced accuracy | 0.6374 |
| Precision | 0.3131 |
| Recall | 0.4685 |
| F1-score | 0.3754 |
| Macro F1 | 0.6106 |
| PR-AUC | **0.3244** |
| ROC-AUC | 0.6920 |
| Brier score | 0.1239 |
| Log loss | 0.4047 |

### Confusion matrix

| | Predicted non-hallucination | Predicted hallucination |
|---|---:|---:|
| Actual non-hallucination | 612 | 147 |
| Actual hallucination | 76 | 67 |

### Interpretation

The classifier detects some hallucination-labelled responses, but its
false-positive and false-negative counts remain substantial.

In particular, the test precision of 31.31% means that
many responses flagged by the classifier are not labelled as
hallucinations in this benchmark.

These results demonstrate why accuracy alone is insufficient and why
error analysis, calibration and benchmark quality matter.

### Bootstrap uncertainty

The test evaluation used 1000 valid
bootstrap resamples.

| Metric | 95% percentile interval |
|---|---|
| PR-AUC | [0.2558, 0.4101] |
| F1 | [0.3068, 0.4370] |

These intervals are conditional on the fixed test predictions and labels;
they do not capture all model-training or model-selection uncertainty.

## Error analysis

The final test audit identified:

| Error type | Count |
|---|---:|
| True negatives | 612 |
| True positives | 67 |
| False positives | 147 |
| False negatives | 76 |

A probability-band analysis and a review worksheet containing up to
20 false positives and 20 false negatives were generated.

The review workflow supports categories such as:

- Factual error
- Unsupported claim or inference
- Contradiction
- Numerical or statistical error
- Reasoning or logic error
- Instruction-following failure
- Formatting or truncation
- Creative-task mismatch
- Annotation ambiguity or noise
- Unverifiable claim

**Review status:** Preliminary assistant-assisted review has been
performed on selected validation errors. Independent human adjudication
of the final test examples has not yet been completed. No inter-annotator
agreement statistic is claimed.

## Technology stack

- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Google Colab
- Google Drive

## Project structure

```text
ModelDoctor/
│
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── primary_benchmark/
│   └── annotated/
│
├── notebooks/
│   └── ModelDoctor_Development.ipynb
│
├── models/
│
├── experiments/
│   ├── baseline_models/
│   ├── word_char_experiment/
│   ├── separate_query_response/
│   ├── feature_ablation/
│   ├── regularisation_svm/
│   ├── calibration_analysis/
│   ├── oof_calibration/
│   └── threshold_stability/
│
├── results/
│   ├── model_selection/
│   └── final_test_evaluation/
│
├── reports/
│   └── MODELDOCTOR_FINAL_TECHNICAL_REPORT.md
│
└── documentation/
```

## Reproducing the project

The development workflow was executed in Google Colab.

1. Obtain the HaluEval dataset from its upstream repository.
2. Place the general-data source file in the expected raw-data directory.
3. Mount Google Drive in Colab.
4. Run the notebook cells in their documented order.
5. Inspect the saved benchmark, experiment configurations and results.

The final test evaluation should be treated as a one-time locked evaluation.
Do not use the test set to select a new model or tune its threshold.

**Dataset source:** [HaluEval — GitHub repository](https://github.com/RUCAIBox/HaluEval)

Check the upstream dataset terms before redistributing dataset files.
Do not commit private data, credentials, or large generated artifacts
without reviewing repository and dataset policies.

## Limitations and future work

Current limitations:

1. The classifier relies on textual patterns rather than external
   evidence retrieval or claim verification.
2. The benchmark is limited to one dataset subset.
3. Binary labels may conflate factual hallucinations with other response
   quality failures.
4. Test precision and recall show substantial room for improvement.
5. Final test error examples still require independent human review.
6. Calibration may change under distribution shift.

Potential future directions:

- Independent human adjudication and reviewer agreement analysis
- Evidence retrieval and claim-level verification
- Evaluation across additional hallucination benchmarks
- Domain-specific error analysis
- Comparison with evidence-aware or semantic approaches

## Research integrity

ModelDoctor reports its measured results, including weaknesses.

The final test set was not used for model fitting, calibration fitting,
model selection or threshold tuning. No model or threshold changes were
made after the final test evaluation.

The project does not claim state-of-the-art performance or complete
hallucination detection.

## Author

Developed as a machine-learning and AI evaluation portfolio project.

---

*ModelDoctor — Detecting model errors is only the first step.
Understanding why they happen is the real objective.*


## Reproducibility and Results

- [Open the reproducibility notebook](notebooks/ModelDoctor_Reproducibility.ipynb)
- [Read the final technical report](reports/MODELDOCTOR_FINAL_TECHNICAL_REPORT.md)

The notebook documents the benchmark construction, experiments, calibration,
threshold selection, and final locked test evaluation. The raw dataset is not
included in this repository.

### Final Test Confusion Matrix

![ModelDoctor final test confusion matrix](results/figures/final_test_confusion_matrix.png)
