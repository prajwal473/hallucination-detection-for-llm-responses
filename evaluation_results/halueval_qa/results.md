# Evaluation Results: HALUEVAL_QA
- **Provider**: `mock`
- **Chosen Method**: `weighted_ensemble`
- **Samples**: 10 total (4 dev / 6 test)
- **Detector Aggregations**: `nli`: mean, `llm_judge`: mean, `self_consistency`: mean

## Response-Level Performance (Held-out Test Split)

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy | Abstentions | Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **nli (mean)** | 0.667 [0.286, 0.909] | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 1.000 | 0.500 | 0 (0.0%) | 0 |
| **llm_judge (mean)** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **self_consistency (mean)** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **weighted_ensemble** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **logistic_calibrator** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
