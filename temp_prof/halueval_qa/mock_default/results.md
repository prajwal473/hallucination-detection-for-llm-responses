# Evaluation Results: HALUEVAL_QA
- **Provider / Model**: `mock` / `default`
- **Data Source**: `FIXTURE`
- **Chosen Method**: `weighted_ensemble`
- **Samples**: 4 total (2 dev / 2 test)
- **Valid Test Evaluated**: 2 (Failed: 0)
- **Detector Aggregations**: `nli`: mean, `llm_judge`: mean, `self_consistency`: mean
- **Ensemble Alternative**: `mean`

## Response-Level Performance (Held-out Test Split)

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy | Abstentions | Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **nli (mean)** | 0.667 [0.000, 1.000] | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 1.000 | 0.500 | 0 (0.0%) | 0 |
| **llm_judge (mean)** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **self_consistency (mean)** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **weighted_ensemble (mean)** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **logistic_calibrator** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |

## Common Non-Abstaining Subset (N = 2)

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **nli** | 0.667 [0.000, 1.000] | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 1.000 | 0.500 |
| **llm_judge** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 |
| **self_consistency** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 |
| **weighted_ensemble** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 |
| **logistic_calibrator** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 |
