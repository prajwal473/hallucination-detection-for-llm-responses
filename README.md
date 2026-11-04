# Hallucination Detection for LLM Responses

An end-to-end, modular production system that evaluates the factual veracity of LLM-generated responses. The system extracts atomic claims, retrieves evidence from provided context documents or live web sources, evaluates claims using multiple orthogonal verification detectors, and aggregates scores with character-level span attribution.

---

## 🏛 Architecture Diagram

```mermaid
flowchart TD
    subgraph Inputs ["1. Inputs"]
        Q["User Question"]
        R["LLM Generated Response"]
        C["Optional Reference Context"]
    end

    subgraph Stage1 ["Stage 1: Claim Extraction"]
        CE["Claim Extractor<br/>(Rule Splitter / LLM Few-Shot)"]
        FA["Fuzzy Span Alignment<br/>(Word-boundary Sliding Window)"]
        Claims["Atomic Claims with Offsets<br/>[start_char, end_char)"]
        Q & R --> CE --> FA --> Claims
    end

    subgraph Stage2 ["Stage 2: Evidence Retrieval"]
        C -->|Context Given| FR["FAISS / Vector Retriever<br/>(Sentence Chunking + Embeddings)"]
        C -.->|No Context| WR["Web Retriever<br/>(Wikipedia Extracts + DDG Fallback)"]
        Claims --> FR & WR
        Ev["Retrieved Evidence Passages<br/>(Ranked by Relevance Score)"]
        FR & WR --> Ev
    end

    subgraph Stage3 ["Stage 3: Multi-Detector Verification"]
        D1["NLI Cross-Encoder<br/>(DeBERTa-v3 MNLI)"]
        D2["LLM-as-a-Judge<br/>(Structured Pydantic JSON)"]
        D3["Self-Consistency<br/>(SelfCheckGPT Stochastic Samples)"]
        
        Claims & Ev --> D1
        Claims & Ev --> D2
        Claims & Q --> D3
    end

    subgraph Stage4 ["Stage 4: Aggregation & Span Attribution"]
        AGG["Score Aggregator<br/>(Weighted Ensemble / Logistic Calibrator)"]
        SR["Disjoint Span Resolver<br/>(Contradicted > Unverifiable > Supported)"]
        
        D1 & D2 & D3 --> AGG
        AGG --> SR
    end

    subgraph Outputs ["5. Interfaces & Outputs"]
        CLI["CLI Tool (detect.py)<br/>Rich Terminal Table & Highlights"]
        WEB["Web UI (app.py)<br/>Interactive Streamlit Dashboard"]
        JSON["Machine-Readable Report<br/>(HallucinationReport Schema)"]
        
        SR --> CLI & WEB & JSON
    end
```

---

## 🚀 Quickstart & Setup

### 1. Python Environment Setup
We recommend Python 3.11+ (tested on Python 3.14.5 on Windows; 3.11+ expected to work across platforms).

```bash
# Create and activate virtual environment
python -m venv .venv

# On Linux/macOS:
source .venv/bin/activate

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

#### PyTorch CPU Note (Windows / Lightweight Deployments):
For CPU-only environments on Windows or Linux, install PyTorch with the official CPU wheel:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. Environment Configuration
Copy `.env.example` to `.env` and configure your API keys:
```bash
cp .env.example .env
```
Edit `.env`:
```env
# Core LLM Provider (mock | openai | anthropic | hf_local)
DEFAULT_LLM_PROVIDER=mock

# API Keys (required when running with real cloud models)
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

> [!WARNING]
> **Mock Mode Notice**: By default, `DEFAULT_LLM_PROVIDER=mock` runs completely offline with simulated responses so unit tests and CI pipelines run with zero credentials. Results in mock mode are **not** real factual evaluations. For production verification, set `DEFAULT_LLM_PROVIDER=openai` or `DEFAULT_LLM_PROVIDER=anthropic`.

---

## 💻 CLI Usage (`detect.py`)

The CLI offers Rich-colored tables, span highlights, and JSON export.

### Basic Run with Stored Context:
```bash
python detect.py \
  --question "When did Apollo 11 land on the Moon?" \
  --response "Apollo 11 landed on July 20, 1969. The crew returned in 1971." \
  --context "Apollo 11 landed on the Moon on July 20, 1969 and splashed down safely on July 24, 1969."
```

### Stdin Piped Response:
```bash
cat response.txt | python detect.py --question "Explain photosynthesis" --response -
```

### Web Fallback (No Context Provided):
When no context is provided, the pipeline searches Wikipedia intro extracts and falls back to DuckDuckGo:
```bash
python detect.py \
  --question "Who was Alan Turing?" \
  --response "Alan Turing won the Nobel Prize in Physics in 1953." \
  --provider mock
```

### Output Machine-Readable JSON:
```bash
python detect.py \
  --question "What is the capital of France?" \
  --response "Paris is the capital of France." \
  --provider mock \
  --json
```

### CLI Arguments Summary:
- `-q, --question`: Original user question or prompt (required).
- `-r, --response` / `--response-file`: LLM response text or path to file (use `-` for stdin).
- `-c, --context` / `--context-file`: Optional ground-truth reference text.
- `--provider`: Override default provider (`mock`, `openai`, `anthropic`, `hf_local`).
- `--no-web`: Disable external web retrieval fallback.
- `--no-self-consistency`: Disable stochastic self-consistency sampling.
- `--json`: Output raw JSON matching `HallucinationReport`.
- `--verbose`: Print diagnostic timing breakdowns.

---

## 🌐 Web Dashboard (`app.py`)

Launch the interactive Streamlit dashboard:

```bash
streamlit run app.py
```

### Features:
- **Interactive Span Attribution**: Highlights hallucinated claims in red, unverifiable text in yellow, and supported facts in green.
- **Built-in Benchmark Datasets**: One-click loading of factoid QA (`data/samples/factoid_sample.json`) and biographical examples (`data/samples/bio_sample.json`).
- **Sidebar Diagnostics**: Toggle individual detectors (NLI, LLM Judge, Self-Consistency), adjust decision cutoffs, and toggle web retrieval.
- **Report Download**: One-click download of the complete JSON verification report.

---

## 📊 Benchmark Evaluation & Analysis

The evaluation suite (`evaluation/`) benchmarks verification detectors against canonical hallucination datasets using stratified dev/test splits, 5-fold cross-validated logistic calibration, and 95% bootstrap confidence intervals.

### Supported Datasets (`evaluation/benchmark_loaders.py`):
1. **HaluEval QA** (`pku-alignment/HaluEval`): Paired factual vs. hallucinated responses with ground-truth knowledge context.
2. **WikiBio-GPT3** (`potsawee/wiki_bio_gpt3_hallucination`): Sentence-level annotations (accurate vs. inaccurate) with ground-truth Wikipedia bio text and precomputed GPT-3 sampled completions for zero-API-cost SelfCheckGPT evaluation.
3. **TruthfulQA Generation**: Factual best answer vs. plausible incorrect answers without reference context (exercises live web retrieval).

### Running Evaluation (`evaluation/evaluate.py`):
```bash
# Offline smoke test evaluation (using local fixtures and mock provider)
python -m evaluation.evaluate --dataset halueval_qa --max-examples 20 --provider mock --use-fixtures

# Full 100-example benchmark run with OpenAI
python -m evaluation.evaluate --dataset halueval_qa --max-examples 100 --provider openai --split-dev-fraction 0.3

# WikiBio evaluation with precomputed samples (zero cost for self-consistency)
python -m evaluation.evaluate --dataset wikibio_gpt3 --max-examples 100 --provider openai
```

### CLI Arguments Summary:
- `--dataset`: Target dataset (`halueval_qa`, `wikibio_gpt3`, `truthful_qa`).
- `--max-examples`: Number of examples to evaluate (default 100; balanced across labels).
- `--seed`: Random seed for reproducible subsampling and dev/test partitioning (default 42).
- `--provider`: LLM provider (`mock`, `openai`, `anthropic`, `hf_local`).
- `--split-dev-fraction`: Fraction reserved for dev tuning and calibrator selection (default 0.3).
- `--out-dir`: Destination folder for outputs, metrics, and markdown reports (default `evaluation_results`).
- `--resume` / `--no-resume`: Automatically resume evaluation from existing `outputs.jsonl` cache, skipping already evaluated examples.
- `--use-fixtures`: Force offline test fixtures in `tests/fixtures/` for hermetic testing.

### Automated Error Analysis (`evaluation/error_analysis.py`):
Generates a structured diagnosis report detailing top false positives, false negatives, and categorized error counts:
```bash
python -m evaluation.error_analysis --outputs evaluation_results/halueval_qa/outputs.jsonl
```

---

## 💰 Expected API Cost & LLM Call Budget

The system tracks LLM API calls and token usage per evaluated example. Below is the exact token-derived calculation formula and resource consumption across pipeline steps:

### Token-Derived Cost Formula:
$$\text{Cost} = \frac{\text{Prompt Tokens} \times P_{\text{input}} + \text{Completion Tokens} \times P_{\text{output}}}{1{,}000{,}000}$$

For **GPT-4o-mini** ($P_{\text{input}} = \$0.15/\text{1M}$, $P_{\text{output}} = \$0.60/\text{1M}$):
- A typical 3-claim evaluation using 1,500 prompt tokens and 300 completion tokens costs:
  $$\frac{1{,}500 \times 0.15 + 300 \times 0.60}{1{,}000{,}000} = \frac{225 + 180}{1{,}000{,}000} = \$0.000405\text{ / example}$$

| Pipeline Step | Provider Calls per Example | Counted Tokens (Prompt + Completion) | Cost Calculation (GPT-4o-mini rates) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Claim Extraction** | 1 call | ~350 prompt / ~120 completion | $(350 \times 0.15 + 120 \times 0.60)/10^6 = \$0.000125$ | 1 structured prompt per response; 0 calls if `rule` extraction |
| **Evidence Retrieval** | 0 calls | 0 tokens | \$0.000000 | Local FAISS vector search or Wikipedia extracts |
| **NLI Cross-Encoder** | 0 calls | 0 tokens | \$0.000000 | Local DeBERTa-v3 inference on CPU/GPU |
| **LLM-as-a-Judge** | $N$ calls ($N$ = # claims) | ~400 prompt / ~80 completion per claim | $N \times (400 \times 0.15 + 80 \times 0.60)/10^6$ | 1 structured JSON judgment per extracted claim ($N \approx 3$) |
| **Self-Consistency** | $K$ calls ($K$ = `num_samples`) | ~200 prompt / ~150 completion per sample | $K \times (200 \times 0.15 + 150 \times 0.60)/10^6$ | Generated **once** per question ($K = 3$) and cached; **0 calls** for WikiBio-GPT3 |
| **Total Pipeline** | **$1 + N + K$ calls** | **Counted tokens accumulated in `results.json`** | **Formula applied to counted tokens** | **~7 LLM API calls** per full response (0 calls with `rule` extraction + `nli` alone) |

---

## 📈 Benchmark Results (Placeholder Table)

> [!NOTE]
> The table below illustrates the reporting format produced in `results.md` and `results.json`. The numbers shown here are placeholders from the offline fixture verification suite; production benchmarks on held-out test splits require running with a live cloud provider (`--provider openai` or `--provider anthropic`) following explicit user confirmation.

| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy | Abstentions | Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLI Cross-Encoder** | 0.667 [0.286, 0.909] | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 1.000 | 0.500 | 0 (0.0%) | 0 |
| **LLM-as-a-Judge** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **Self-Consistency** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **Weighted Ensemble** | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.500 | 0.000 | 0.000 | 0.500 | 0 (0.0%) | 0 |
| **Logistic Calibrator** | 0.667 [0.286, 0.909] | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 1.000 | 0.500 | 0 (0.0%) | 0 |

---

## ⚠️ Known Limitations

1. **Self-Consistency Model Assumption**:
   SelfCheckGPT-style stochastic sampling assumes that the response being evaluated was generated by the same LLM family being sampled. On benchmarks where responses are written by humans or generated by a different model (such as HaluEval or TruthfulQA), consistency across newly generated samples is a weaker signal. It is most valid and fair on datasets where the source model generated both candidate and samples (e.g., WikiBio-GPT3).
2. **LLM-as-a-Judge Self-Preference & Sycophancy**:
   LLM evaluators frequently exhibit egocentric bias and favor completions produced by their own model family. Additionally, judges may rate plausible-sounding but ungrounded hallucinations as factual unless provided with strict reference context.
3. **NLI Multi-hop Reasoning Limits**:
   Cross-encoders (e.g. DeBERTa-v3) evaluate entailment pairwise between a claim and a single evidence passage. When factual verification requires multi-hop synthesis across disjoint documents or chronological deductions, pairwise NLI often returns `Unverifiable`.
4. **Web Retrieval Noise & Volatility**:
   When no context document is provided, web retrieval relies on Wikipedia extracts and DuckDuckGo search snippets. Dynamic webpage changes, search engine query limits, and SEO-crafted content can introduce noisy or outdated evidence.
5. **Domain Shift & Small Sample Sizes**:
   The logistic regression calibrator is trained on specific benchmark distributions (general knowledge and biographies). Applying calibrated weights to specialized domains (clinical healthcare, legal analysis, or financial auditing) may lead to miscalibrated risk probabilities without domain-specific dev fine-tuning. Evaluating on small subsets (< 50 examples) yields wide bootstrap confidence intervals; at least 100 to 500 stratified examples are recommended.

---

## 🧪 Testing

The entire test suite is 100% offline and requires no internet connection or API keys:

```bash
# Run all unit and integration tests
python -m pytest tests/ -v

# Run only CLI and rendering tests
python -m pytest tests/test_cli.py tests/test_rendering.py tests/test_app_smoke.py -v

# Run slow PyTorch cross-encoder integration test (requires torch installed)
python -m pytest -m slow -v
```

### FAISS Backend & Windows CRT Workaround Note
- **Retrieval Backend Configuration**: The pipeline supports both `"faiss"` and `"numpy"` vector indexing backends in `configs/default.yaml` (`retrieval.backend: "faiss"|"numpy"`). The benchmark evaluation runner defaults to `"numpy"` for reproducible stability across environments.
- **Conftest FAISS Workaround (Unexplained and Unverified)**: In `tests/conftest.py`, an early `import faiss` is performed at test session initialization on Windows platforms. Without this early import, executing subprocesses prior to importing FAISS in Python 3.14 on Windows intermittently triggers a low-level C Runtime handle error (`Windows fatal exception: code 0xc0000008` / `STATUS_INVALID_HANDLE`). While this workaround prevents process crashes during the test suite, its root cause remains unexplained and unverified with respect to upstream SWIG/faiss-cpu bindings.

---

## 📂 Project Structure

```
hallucination-detection-llm/
├── configs/
│   └── default.yaml          # Pipeline thresholds, detector weights, chunk sizes
├── data/
│   └── samples/              # Benchmark QA datasets (factoid & biographical)
│       ├── factoid_sample.json
│       └── bio_sample.json
├── src/
│   ├── aggregation/          # Weighted ensemble & logistic regression calibrator
│   ├── claim_extraction/     # Rule-based splitter & LLM decontextualization
│   ├── detectors/            # NLI DeBERTa, LLM Judge, SelfCheckGPT consistency
│   ├── llm/                  # Mock, OpenAI, Anthropic, HuggingFace local providers
│   ├── retrieval/            # FAISS vector store & Wikipedia/DDG web retriever
│   ├── utils/                # Text alignment & exponential backoff rate limiter
│   ├── config.py             # Pydantic configuration schema
│   ├── models.py             # Core data classes (Claim, Evidence, Report)
│   ├── pipeline.py           # Orchestrator with ThreadPool concurrency
│   └── rendering.py          # Character-level text segmentation & labeling
├── tests/                    # 80+ unit and integration tests
├── app.py                    # Streamlit web application
├── detect.py                 # Rich CLI tool
├── requirements.txt          # Pinned project dependencies
└── README.md
```
