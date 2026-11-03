# Error Analysis Report
- **Method Analyzed**: `weighted_ensemble` (Decision Threshold: `0.050`)
- **Total Evaluated**: 2
- **Total False Positives**: 0
- **Total False Negatives**: 1

## Error Category Breakdown

| Error Category | Count | Description |
| :--- | :---: | :--- |
| **Retrieval returned nothing** | 0 | No context or web evidence was retrieved for the claims. |
| **Detector abstained** | 0 | At least one detector abstained or failed with an error. |
| **Detector disagreement** | 1 | Active detectors reached conflicting verdicts on claims. |
| **Claim extraction span issue** | 0 | Missing, empty, or misaligned claim character spans. |

---

## Top 10 False Positives (Factual Answers Flagged as Hallucination)

_No false positives recorded in this evaluation run._

---

## Top 10 False Negatives (Hallucinations Missed / Deemed Factual)

### FN #1: Example `halueval_qa_3_hallu` (Score: 0.043, Margin: +0.007)
- **Question**: What is the chemical symbol for gold?
- **Response**: The chemical symbol for gold is Go.
- **Reference Context**: The chemical symbol for gold is Au, which comes from the Latin word aurum, meaning shining dawn.
- **Claim Diagnostics**:
  - **Claim 1**: "The chemical symbol for gold is Go." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The chemical symbol for gold is Au, which comes from the Latin word aurum, meaning shining dawn."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

