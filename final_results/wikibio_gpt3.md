# Evaluation Results: WIKIBIO_GPT3
- **Provider / Model**: `none` (NLI-only, no LLM)
- **Data Source**: `HF`
- **Chosen Method**: `NLI-only`
- **Samples**: 40 total (12 dev / 28 test)
- **Valid Test Evaluated**: 28 (Failed: 0)
- **Incomplete Examples (Excluded)**: 0
- **Per-Claim No Evidence**: 0 / 290 (0.0%)
- **LLM Calls Used**: 0
- **Token Usage**: 0 tokens (NLI-only, no LLM) | Estimated Cost: $0.0000
- **Response Class Balance**: 28 positive (70.0%) / 12 negative (30.0%)
- **Detector Aggregations**: `nli`: noisy_or, `llm_judge`: mean, `self_consistency`: mean

## Response-Level Performance (Held-out Test Split)

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy | Abstentions | Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLI-only** | 0.783 [0.634, 0.902] | 0.881 [0.731, 0.984] | 0.935 | 0.643 | 1.000 | 0.643 | 0 (0.0%) | 0 |

## Sentence-Level Performance (WikiBio-GPT3)
- **Evaluated Sentences**: 200
- **Uncovered Sentences Excluded**: 1

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLI-only** | 0.683 [0.619, 0.741] | 0.671 [0.629, 0.718] | 0.656 | 0.518 | 1.000 | 0.535 |
