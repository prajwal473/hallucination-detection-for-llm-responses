# Evaluation Results: HALUEVAL_QA
- **Provider / Model**: `none` (NLI-only, no LLM)
- **Data Source**: `HF`
- **Chosen Method**: `NLI-only`
- **Samples**: 200 total (60 dev / 140 test)
- **Valid Test Evaluated**: 140 (Failed: 0)
- **Incomplete Examples (Excluded)**: 0
- **Per-Claim No Evidence**: 0 / 203 (0.0%)
- **LLM Calls Used**: 0
- **Token Usage**: 0 tokens (NLI-only, no LLM) | Estimated Cost: $0.0000
- **Response Class Balance**: 100 positive (50.0%) / 100 negative (50.0%)
- **Detector Aggregations**: `nli`: mean, `llm_judge`: mean, `self_consistency`: mean

## Response-Level Performance (Held-out Test Split)

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy | Abstentions | Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLI-only** | 0.684 [0.599, 0.764] | 0.671 [0.582, 0.760] | 0.635 | 0.614 | 0.771 | 0.643 | 0 (0.0%) | 0 |
