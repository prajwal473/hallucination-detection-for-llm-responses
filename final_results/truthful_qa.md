# Evaluation Results: TRUTHFUL_QA
- **Provider / Model**: `none` (NLI-only, no LLM)
- **Data Source**: `HF`
- **Chosen Method**: `NLI-only`
- **Samples**: 200 total (60 dev / 140 test)
- **Valid Test Evaluated**: 140 (Failed: 0)
- **Incomplete Examples (Excluded)**: 0
- **Per-Claim No Evidence**: 0 / 208 (0.0%)
- **LLM Calls Used**: 0
- **Token Usage**: 0 tokens (NLI-only, no LLM) | Estimated Cost: $0.0000
- **Response Class Balance**: 100 positive (50.0%) / 100 negative (50.0%)
- **Detector Aggregations**: `nli`: noisy_or, `llm_judge`: mean, `self_consistency`: mean

## Response-Level Performance (Held-out Test Split)

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy | Abstentions | Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLI-only** | 0.657 [0.579, 0.726] | 0.439 [0.346, 0.525] | 0.477 | 0.496 | 0.971 | 0.493 | 0 (0.0%) | 0 |
