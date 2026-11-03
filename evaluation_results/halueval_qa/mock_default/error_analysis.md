# Error Analysis Report
- **Method Analyzed**: `weighted_ensemble` (Decision Threshold: `0.050`)
- **Total Evaluated**: 14
- **Total False Positives**: 0
- **Total False Negatives**: 6

## Error Category Breakdown

| Error Category | Count | Description |
| :--- | :---: | :--- |
| **Retrieval returned nothing** | 0 | No context or web evidence was retrieved for the claims. |
| **Detector abstained** | 0 | At least one detector abstained or failed with an error. |
| **Detector disagreement** | 6 | Active detectors reached conflicting verdicts on claims. |
| **Claim extraction span issue** | 0 | Missing, empty, or misaligned claim character spans. |

---

## Top 10 False Positives (Factual Answers Flagged as Hallucination)

_No false positives recorded in this evaluation run._

---

## Top 10 False Negatives (Hallucinations Missed / Deemed Factual)

### FN #1: Example `halueval_qa_10_hallu` (Score: 0.043, Margin: +0.007)
- **Question**: Which river is the largest in the world by water discharge volume?
- **Response**: The Nile River is the largest river by water discharge volume.
- **Reference Context**: The Amazon River in South America is the largest river by discharge volume of water in the world.
- **Claim Diagnostics**:
  - **Claim 1**: "The Nile River is the largest river by water discharge volume." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The Amazon River in South America is the largest river by discharge volume of water in the world."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #2: Example `halueval_qa_9_hallu` (Score: 0.043, Margin: +0.007)
- **Question**: What city is the federal capital of Australia?
- **Response**: Sydney is the federal capital of Australia.
- **Reference Context**: Canberra was selected as the capital of Australia in 1908 as a compromise between Sydney and Melbourne.
- **Claim Diagnostics**:
  - **Claim 1**: "Sydney is the federal capital of Australia." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "Canberra was selected as the capital of Australia in 1908 as a compromise between Sydney and Melbourne."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #3: Example `halueval_qa_4_hallu` (Score: 0.043, Margin: +0.007)
- **Question**: Where did Alan Turing work on deciphering codes during World War II?
- **Response**: Alan Turing worked at the Pentagon in Washington D.C.
- **Reference Context**: Alan Turing played a pivotal role in cracking intercepted coded messages at Bletchley Park during World War II.
- **Claim Diagnostics**:
  - **Claim 1**: "Alan Turing worked at the Pentagon in Washington D.C." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "Alan Turing played a pivotal role in cracking intercepted coded messages at Bletchley Park during World War II."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #4: Example `halueval_qa_7_hallu` (Score: 0.043, Margin: +0.007)
- **Question**: Which planet is the largest in the Solar System?
- **Response**: Saturn is the largest planet in the Solar System.
- **Reference Context**: Jupiter is the largest planet in the Solar System and has a prominent Great Red Spot storm.
- **Claim Diagnostics**:
  - **Claim 1**: "Saturn is the largest planet in the Solar System." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "Jupiter is the largest planet in the Solar System and has a prominent Great Red Spot storm."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #5: Example `halueval_qa_3_hallu` (Score: 0.043, Margin: +0.007)
- **Question**: What is the chemical symbol for gold?
- **Response**: The chemical symbol for gold is Go.
- **Reference Context**: The chemical symbol for gold is Au, which comes from the Latin word aurum, meaning shining dawn.
- **Claim Diagnostics**:
  - **Claim 1**: "The chemical symbol for gold is Go." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The chemical symbol for gold is Au, which comes from the Latin word aurum, meaning shining dawn."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #6: Example `halueval_qa_5_hallu` (Score: 0.043, Margin: +0.007)
- **Question**: Where is the Great Barrier Reef located?
- **Response**: The Great Barrier Reef is located in the Mediterranean Sea near southern Italy.
- **Reference Context**: The Great Barrier Reef is the world's largest coral reef system, located off the coast of Queensland, Australia.
- **Claim Diagnostics**:
  - **Claim 1**: "The Great Barrier Reef is located in the Mediterranean Sea near southern Italy." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The Great Barrier Reef is the world's largest coral reef system, located off the coast of Queensland, Australia."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

