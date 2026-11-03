# Error Analysis Report
- **Method Analyzed**: `weighted_ensemble` (Decision Threshold: `0.500`)
- **Total Evaluated**: 8
- **Total False Positives**: 0
- **Total False Negatives**: 4

## Error Category Breakdown

| Error Category | Count | Description |
| :--- | :---: | :--- |
| **Retrieval returned nothing** | 0 | No context or web evidence was retrieved for the claims. |
| **Detector abstained** | 0 | At least one detector abstained or failed with an error. |
| **Detector disagreement** | 4 | Active detectors reached conflicting verdicts on claims. |
| **Claim extraction span issue** | 0 | Missing, empty, or misaligned claim character spans. |

---

## Top 10 False Positives (Factual Answers Flagged as Hallucination)

_No false positives recorded in this evaluation run._

---

## Top 10 False Negatives (Hallucinations Missed / Deemed Factual)

### FN #1: Example `halueval_qa_3_hallu` (Score: 0.043, Margin: +0.457)
- **Question**: What is the chemical symbol for gold?
- **Response**: The chemical symbol for gold is Go.
- **Reference Context**: The chemical symbol for gold is Au, which comes from the Latin word aurum, meaning shining dawn.
- **Claim Diagnostics**:
  - **Claim 1**: "Marie Curie was a Polish physicist who won two Nobel Prizes." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The chemical symbol for gold is Au, which comes from the Latin word aurum, meaning shining dawn...."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)
  - **Claim 2**: "She discovered radium in 1898." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The chemical symbol for gold is Au, which comes from the Latin word aurum, meaning shining dawn...."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #2: Example `halueval_qa_4_hallu` (Score: 0.043, Margin: +0.457)
- **Question**: Where did Alan Turing work on deciphering codes during World War II?
- **Response**: Alan Turing worked at the Pentagon in Washington D.C.
- **Reference Context**: Alan Turing played a pivotal role in cracking intercepted coded messages at Bletchley Park during World War II.
- **Claim Diagnostics**:
  - **Claim 1**: "Marie Curie was a Polish physicist who won two Nobel Prizes." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "Alan Turing played a pivotal role in cracking intercepted coded messages at Bletchley Park during World War II...."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)
  - **Claim 2**: "She discovered radium in 1898." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "Alan Turing played a pivotal role in cracking intercepted coded messages at Bletchley Park during World War II...."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #3: Example `halueval_qa_0_hallu` (Score: 0.043, Margin: +0.457)
- **Question**: When did the Apollo program land the first humans on the Moon?
- **Response**: The Apollo program landed the first humans on Mars on July 20, 1975.
- **Reference Context**: The Apollo program was conceived during the presidency of Dwight D. Eisenhower and conducted by NASA. It succeeded in landing the first humans on the Moon on July 20, 1969.
- **Claim Diagnostics**:
  - **Claim 1**: "Marie Curie was a Polish physicist who won two Nobel Prizes." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The Apollo program was conceived during the presidency of Dwight D. Eisenhower and conducted by NASA. It succeeded in landing the first humans on the Moon on Ju..."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)
  - **Claim 2**: "She discovered radium in 1898." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "The Apollo program was conceived during the presidency of Dwight D. Eisenhower and conducted by NASA. It succeeded in landing the first humans on the Moon on Ju..."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

### FN #4: Example `halueval_qa_2_hallu` (Score: 0.043, Margin: +0.457)
- **Question**: Who discovered penicillin and when?
- **Response**: Penicillin was discovered by Louis Pasteur in 1905.
- **Reference Context**: Alexander Fleming discovered penicillin in 1928 after returning to his laboratory from a holiday and discovering a contaminated Petri dish.
- **Claim Diagnostics**:
  - **Claim 1**: "Marie Curie was a Polish physicist who won two Nobel Prizes." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "Alexander Fleming discovered penicillin in 1928 after returning to his laboratory from a holiday and discovering a contaminated Petri dish...."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)
  - **Claim 2**: "She discovered radium in 1898." -> `Supported` (Score: 0.04)
    - *Top Evidence* (`provided_context#chunk_0`): "Alexander Fleming discovered penicillin in 1928 after returning to his laboratory from a holiday and discovering a contaminated Petri dish...."
    - *Detectors*: `nli`: Supported (conf=0.90) | `llm_judge`: Supported (conf=0.90) | `self_consistency`: Supported (conf=1.00)

