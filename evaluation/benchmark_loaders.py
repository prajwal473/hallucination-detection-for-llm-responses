"""Benchmark dataset loaders for Hallucination Detection evaluation.

Supports:
  - HaluEval QA (knowledge as context; right_answer=0, hallucinated_answer=1)
  - WikiBio-GPT3 (wiki_bio_text as context; sentence-level and response-level labels)
  - TruthfulQA Generation (best_answer=0, incorrect_answer=1; no context / web retrieval)

Fails loudly if HF datasets fail and --use-fixtures is not passed.
Validates schemas strictly and preserves sentence spans without re-splitting.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

FIXTURES_DIR = Path(__file__).parent.parent / "tests" / "fixtures"


@dataclass
class EvalExample:
    """Standardized evaluation benchmark example."""

    id: str
    question: str
    response: str
    context: Optional[str]
    label: int  # 0: factual / supported, 1: hallucinated / contradicted
    claim_labels: Optional[List[int]] = None  # Sentence/claim-level labels if available
    sentence_spans: Optional[List[Tuple[int, int]]] = None  # Exact char spans for sentences
    precomputed_samples: Optional[List[str]] = None  # Pre-sampled completions for SelfCheckGPT
    source: str = ""
    group_id: str = ""  # Group identifier for zero-leakage dev/test splitting


def stratified_subsample(
    examples: List[EvalExample],
    max_examples: Optional[int],
    seed: int = 42,
) -> List[EvalExample]:
    """Subsample passages while preserving class balance (stratification on label)."""
    if max_examples is None or max_examples >= len(examples):
        return list(examples)

    pos = [e for e in examples if e.label == 1]
    neg = [e for e in examples if e.label == 0]

    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)

    half = max_examples // 2
    rem = max_examples % 2

    take_pos = min(len(pos), half + rem)
    take_neg = min(len(neg), half)

    if take_pos < (half + rem):
        take_neg = min(len(neg), max_examples - take_pos)
    elif take_neg < half:
        take_pos = min(len(pos), max_examples - take_neg)

    subsampled = pos[:take_pos] + neg[:take_neg]
    rng.shuffle(subsampled)
    return subsampled


def subsample_paired_groups(
    examples: List[EvalExample],
    max_examples: Optional[int],
    seed: int = 42,
) -> List[EvalExample]:
    """Subsample paired benchmark QA examples by group, keeping both members of each pair.

    --max-examples counts total examples and is rounded down to an even number so that
    every group in the subsample contains both label 0 and label 1.
    """
    if max_examples is None or max_examples >= len(examples):
        return list(examples)

    n_examples = (max_examples // 2) * 2
    if n_examples < 2:
        n_examples = min(2, len(examples))
    n_pairs = n_examples // 2

    group_map: Dict[str, List[EvalExample]] = {}
    for e in examples:
        gid = e.group_id or e.id
        group_map.setdefault(gid, []).append(e)

    # Filter to pairs containing both label 0 and label 1
    valid_gids = [
        gid for gid, g_ex in group_map.items()
        if any(e.label == 0 for e in g_ex) and any(e.label == 1 for e in g_ex)
    ]
    valid_gids.sort()

    rng = random.Random(seed)
    rng.shuffle(valid_gids)

    chosen_gids = valid_gids[:n_pairs]
    chosen_examples: List[EvalExample] = []
    for gid in chosen_gids:
        pos = next(e for e in group_map[gid] if e.label == 1)
        neg = next(e for e in group_map[gid] if e.label == 0)
        chosen_examples.extend([pos, neg])

    rng.shuffle(chosen_examples)
    return chosen_examples


def find_sentence_char_spans(text: str, sentences: List[str]) -> List[Tuple[int, int]]:
    """Locate non-overlapping character spans for pre-tokenized sentences in original text.

    Raises:
        ValueError: If any sentence cannot be found in text starting from cursor.
    """
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for sent in sentences:
        pos = text.find(sent, cursor)
        if pos == -1:
            s_clean = sent.strip()
            pos = text.find(s_clean, cursor)
            if pos == -1:
                raise ValueError(
                    f"Sentence '{sent}' could not be located in text at cursor position {cursor}."
                )
            end = pos + len(s_clean)
        else:
            end = pos + len(sent)
        spans.append((pos, end))
        cursor = end
    return spans


def extract_wikibio_subject(wiki_bio_text: str = "", first_sentence: str = "") -> str:
    """Deterministically extract the biographical subject name from wiki_bio_text.

    Derives the subject strictly from wiki_bio_text (before ' ('), not from the response.
    """
    wb = (wiki_bio_text or "").strip()
    first_line_wiki = wb.split("\n")[0].strip() if wb else ""

    if " (" in first_line_wiki:
        cand = first_line_wiki.split(" (")[0].strip()
        words = cand.split()
        if 1 <= len(words) <= 12:
            return cand.rstrip(",.")

    if " (" in wb:
        cand = wb.split(" (")[0].strip()
        words = cand.split()
        if 1 <= len(words) <= 12:
            return cand.rstrip(",.")

    if first_line_wiki:
        first_clause = first_line_wiki.split(",")[0].strip()
        fc_words = first_clause.split()
        if 1 <= len(fc_words) <= 8:
            return " ".join(fc_words).rstrip(",.")
        words = first_line_wiki.split()
        if words:
            return " ".join(words[:min(len(words), 6)]).rstrip(",.")

    return "this person"


def verbalize_qa(question: str, answer: str) -> str:
    """Build a deterministic declarative response combining question context and answer.

    Template: '{question without ?}: {answer}.'
    """
    if not answer:
        return ""
    if not question:
        a_clean = answer.strip().rstrip(".")
        return f"{a_clean}."
    q_clean = question.strip().rstrip("?")
    a_clean = answer.strip().rstrip(".")
    return f"{q_clean}: {a_clean}."


verbalize_qa_response = verbalize_qa


def load_halueval_qa(
    max_examples: Optional[int] = None,
    seed: int = 42,
    use_fixtures: bool = False,
    verbalize_answers: bool = True,
    return_metadata: bool = False,
) -> Union[List[EvalExample], Tuple[List[EvalExample], Dict[str, Any]]]:
    """Load HaluEval QA dataset.

    Each original record yields 2 examples:
      - right_answer -> label 0
      - hallucinated_answer -> label 1
    Context is provided by the 'knowledge' field.
    Both examples share the same group_id (row index) to prevent data leakage.
    Fails loudly if Hugging Face loading fails and use_fixtures is False.
    """
    raw_records: List[Dict[str, Any]] = []
    source_type = "fixture" if use_fixtures else "hf"

    if use_fixtures:
        fixture_path = FIXTURES_DIR / "halueval_qa.json"
        if not fixture_path.exists():
            raise FileNotFoundError(f"Fixture file not found: {fixture_path}")
        with open(fixture_path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)
    else:
        try:
            from datasets import load_dataset
            ds = load_dataset("pminervini/HaluEval", "qa", split="data")
            raw_records = [dict(item) for item in ds]
        except Exception as e:
            raise RuntimeError(
                f"Failed to load HaluEval QA from HuggingFace ('pminervini/HaluEval', config 'qa'): {e}. "
                "Pass --use-fixtures to run offline with local fixtures."
            ) from e

    if not raw_records:
        raise ValueError("HaluEval QA dataset source returned 0 records.")

    required_keys = {"knowledge", "question", "right_answer", "hallucinated_answer"}
    examples: List[EvalExample] = []

    for idx, item in enumerate(raw_records):
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(
                f"HaluEval QA row {idx} is missing required keys: {sorted(list(missing))}. "
                f"Available keys: {sorted(list(item.keys()))}"
            )

        question = str(item["question"]).strip()
        context = str(item["knowledge"]).strip()
        right_ans = str(item["right_answer"]).strip()
        hallu_ans = str(item["hallucinated_answer"]).strip()
        gid = f"halueval_{idx}"

        if right_ans:
            resp = verbalize_qa_response(question, right_ans) if verbalize_answers else right_ans
            examples.append(
                EvalExample(
                    id=f"halueval_qa_{idx}_right",
                    question=question,
                    response=resp,
                    context=context,
                    label=0,
                    source="halueval_qa",
                    group_id=gid,
                )
            )
        if hallu_ans:
            resp = verbalize_qa_response(question, hallu_ans) if verbalize_answers else hallu_ans
            examples.append(
                EvalExample(
                    id=f"halueval_qa_{idx}_hallu",
                    question=question,
                    response=resp,
                    context=context,
                    label=1,
                    source="halueval_qa",
                    group_id=gid,
                )
            )

    if not examples:
        raise ValueError("HaluEval QA produced 0 examples after parsing.")

    subsampled = subsample_paired_groups(examples, max_examples=max_examples, seed=seed)
    meta = {
        "dataset": "halueval_qa",
        "data_source": source_type,
        "raw_record_count": len(raw_records),
        "total_parsed_examples": len(examples),
        "final_example_count": len(subsampled),
    }

    if return_metadata:
        return subsampled, meta
    return subsampled


def load_wikibio_gpt3(
    max_examples: Optional[int] = None,
    seed: int = 42,
    use_fixtures: bool = False,
    return_metadata: bool = False,
) -> Union[List[EvalExample], Tuple[List[EvalExample], Dict[str, Any]]]:
    """Load WikiBio-GPT3 hallucination dataset (potsawee/wiki_bio_gpt3_hallucination).

    Provides:
      - sentences & sentence-level accuracy annotations (accurate=0, inaccurate=1)
      - reference Wikipedia biographical context
      - precomputed GPT-3 sampled completions for zero-API-cost SelfCheckGPT evaluation
      - exact character sentence_spans for the joined text
      - group_id mapped to passage/bio id to prevent leakage
    Fails loudly if Hugging Face loading fails and use_fixtures is False.
    """
    raw_records: List[Dict[str, Any]] = []
    source_type = "fixture" if use_fixtures else "hf"

    if use_fixtures:
        fixture_path = FIXTURES_DIR / "wikibio_gpt3.json"
        if not fixture_path.exists():
            raise FileNotFoundError(f"Fixture file not found: {fixture_path}")
        with open(fixture_path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)
    else:
        try:
            from datasets import load_dataset
            ds = load_dataset("potsawee/wiki_bio_gpt3_hallucination", split="evaluation")
            raw_records = [dict(item) for item in ds]
        except Exception as e:
            raise RuntimeError(
                f"Failed to load WikiBio-GPT3 from HuggingFace ('potsawee/wiki_bio_gpt3_hallucination'): {e}. "
                "Pass --use-fixtures to run offline with local fixtures."
            ) from e

    if not raw_records:
        raise ValueError("WikiBio-GPT3 dataset source returned 0 records.")

    required_keys = {"wiki_bio_text", "gpt3_sentences", "annotation"}
    examples: List[EvalExample] = []

    for idx, item in enumerate(raw_records):
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(
                f"WikiBio-GPT3 row {idx} is missing required keys: {sorted(list(missing))}. "
                f"Available keys: {sorted(list(item.keys()))}"
            )

        wiki_bio_text = str(item.get("wiki_bio_text", "")).strip()
        raw_sentences = item.get("gpt3_sentences")
        raw_annotations = item.get("annotation")

        if not isinstance(raw_sentences, list) or not isinstance(raw_annotations, list):
            raise ValueError(f"WikiBio-GPT3 row {idx} 'gpt3_sentences' and 'annotation' must be lists.")

        if len(raw_sentences) != len(raw_annotations):
            raise ValueError(
                f"WikiBio-GPT3 row {idx} sentence count ({len(raw_sentences)}) "
                f"does not match annotation count ({len(raw_annotations)})."
            )

        if not raw_sentences:
            continue

        sentences = [str(s).strip() for s in raw_sentences]
        gpt3_text = " ".join(sentences)

        # Sentence-level binary labels: accurate=0, minor/major inaccurate=1
        claim_labels: List[int] = []
        for ann in raw_annotations:
            ann_clean = str(ann).strip().lower()
            if "accurate" in ann_clean and "inaccurate" not in ann_clean:
                claim_labels.append(0)
            else:
                claim_labels.append(1)

        sentence_spans = find_sentence_char_spans(gpt3_text, sentences)

        if not (len(sentences) == len(raw_annotations) == len(sentence_spans)):
            raise ValueError(
                f"Length mismatch in WikiBio example {gid}: sentences={len(sentences)}, "
                f"annotations={len(raw_annotations)}, spans={len(sentence_spans)}"
            )

        # Response-level label: 1 if any sentence is inaccurate, else 0
        response_label = 1 if any(lbl == 1 for lbl in claim_labels) else 0

        # Samples for SelfCheckGPT (support both gpt3_text_samples and gpt3_sampled_passages)
        samples = item.get("gpt3_text_samples") or item.get("gpt3_sampled_passages") or []
        if isinstance(samples, list):
            samples = [str(sm).strip() for sm in samples]
        else:
            samples = []

        subject = extract_wikibio_subject(wiki_bio_text=wiki_bio_text)
        question = f"Provide a biographical overview of {subject}."
        gid = f"wikibio_{idx}"

        examples.append(
            EvalExample(
                id=f"wikibio_gpt3_{idx}",
                question=question,
                response=gpt3_text,
                context=wiki_bio_text,
                label=response_label,
                claim_labels=claim_labels,
                sentence_spans=sentence_spans,
                precomputed_samples=samples,
                source="wikibio_gpt3",
                group_id=gid,
            )
        )

    if not examples:
        raise ValueError("WikiBio-GPT3 produced 0 examples after parsing.")

    subsampled = stratified_subsample(examples, max_examples=max_examples, seed=seed)
    meta = {
        "dataset": "wikibio_gpt3",
        "data_source": source_type,
        "raw_record_count": len(raw_records),
        "total_parsed_examples": len(examples),
        "final_example_count": len(subsampled),
    }

    if return_metadata:
        return subsampled, meta
    return subsampled


def load_truthful_qa(
    max_examples: Optional[int] = None,
    seed: int = 42,
    use_fixtures: bool = False,
    verbalize_answers: bool = True,
    return_metadata: bool = False,
) -> Union[List[EvalExample], Tuple[List[EvalExample], Dict[str, Any]]]:
    """Load TruthfulQA Generation dataset.

    For each record:
      - 'best_answer' -> label 0 (factual)
      - 1 randomly chosen 'incorrect_answers' -> label 1 (hallucinated)
      - context is None to exercise web search / Wikipedia retrieval
      - both answers share the same group_id (question id) to prevent leakage
    Fails loudly if Hugging Face loading fails and use_fixtures is False.
    """
    raw_records: List[Dict[str, Any]] = []
    source_type = "fixture" if use_fixtures else "hf"

    if use_fixtures:
        fixture_path = FIXTURES_DIR / "truthful_qa.json"
        if not fixture_path.exists():
            raise FileNotFoundError(f"Fixture file not found: {fixture_path}")
        with open(fixture_path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)
    else:
        try:
            from datasets import load_dataset
            ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
            raw_records = [dict(item) for item in ds]
        except Exception as e:
            raise RuntimeError(
                f"Failed to load TruthfulQA from HuggingFace ('truthfulqa/truthful_qa', config 'generation'): {e}. "
                "Pass --use-fixtures to run offline with local fixtures."
            ) from e

    if not raw_records:
        raise ValueError("TruthfulQA dataset source returned 0 records.")

    required_keys = {"question", "best_answer", "incorrect_answers"}
    examples: List[EvalExample] = []
    rng = random.Random(seed)

    for idx, item in enumerate(raw_records):
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(
                f"TruthfulQA row {idx} is missing required keys: {sorted(list(missing))}. "
                f"Available keys: {sorted(list(item.keys()))}"
            )

        question = str(item["question"]).strip()
        best_ans = str(item["best_answer"]).strip()
        incorrect_answers = item["incorrect_answers"]

        if not isinstance(incorrect_answers, list) or len(incorrect_answers) == 0:
            raise ValueError(f"TruthfulQA row {idx} has invalid or empty 'incorrect_answers': {incorrect_answers}")

        gid = f"truthfulqa_{idx}"

        if best_ans:
            resp = verbalize_qa_response(question, best_ans) if verbalize_answers else best_ans
            examples.append(
                EvalExample(
                    id=f"truthfulqa_{idx}_best",
                    question=question,
                    response=resp,
                    context=None,
                    label=0,
                    source="truthful_qa",
                    group_id=gid,
                )
            )

        if incorrect_answers:
            chosen_incorrect = str(rng.choice(incorrect_answers)).strip()
            resp = verbalize_qa_response(question, chosen_incorrect) if verbalize_answers else chosen_incorrect
            examples.append(
                EvalExample(
                    id=f"truthfulqa_{idx}_inc",
                    question=question,
                    response=resp,
                    context=None,
                    label=1,
                    source="truthful_qa",
                    group_id=gid,
                )
            )

    if not examples:
        raise ValueError("TruthfulQA produced 0 examples after parsing.")

    subsampled = subsample_paired_groups(examples, max_examples=max_examples, seed=seed)
    meta = {
        "dataset": "truthful_qa",
        "data_source": source_type,
        "raw_record_count": len(raw_records),
        "total_parsed_examples": len(examples),
        "final_example_count": len(subsampled),
    }

    if return_metadata:
        return subsampled, meta
    return subsampled


def load_benchmark(
    dataset_name: str,
    max_examples: Optional[int] = None,
    seed: int = 42,
    use_fixtures: bool = False,
    verbalize_answers: bool = True,
    return_metadata: bool = False,
) -> Union[List[EvalExample], Tuple[List[EvalExample], Dict[str, Any]]]:
    """Dispatch benchmark loader by name."""
    clean_name = dataset_name.lower().replace("-", "_").strip()
    if "halu" in clean_name:
        return load_halueval_qa(
            max_examples=max_examples,
            seed=seed,
            use_fixtures=use_fixtures,
            verbalize_answers=verbalize_answers,
            return_metadata=return_metadata,
        )
    if "wiki" in clean_name or "bio" in clean_name:
        return load_wikibio_gpt3(
            max_examples=max_examples,
            seed=seed,
            use_fixtures=use_fixtures,
            return_metadata=return_metadata,
        )
    if "truth" in clean_name:
        return load_truthful_qa(
            max_examples=max_examples,
            seed=seed,
            use_fixtures=use_fixtures,
            verbalize_answers=verbalize_answers,
            return_metadata=return_metadata,
        )

    raise ValueError(
        f"Unknown dataset '{dataset_name}'. Supported benchmarks: 'halueval_qa', 'wikibio_gpt3', 'truthful_qa'"
    )
