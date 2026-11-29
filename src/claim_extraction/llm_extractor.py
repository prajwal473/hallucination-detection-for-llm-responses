"""LLM-based atomic claim extractor with decontextualization and fallback."""

from __future__ import annotations

import logging
from typing import List, Optional
from src.claim_extraction.base import BaseClaimExtractor
from src.claim_extraction.rule_extractor import RuleClaimExtractor
from src.llm.base import BaseLLMProvider
from src.models import Claim, ClaimListPayload
from src.utils.text_utils import clean_claim_text, find_best_span

logger = logging.getLogger(__name__)

CLAIM_EXTRACTION_SYSTEM_PROMPT = """You are an expert NLP system tasked with extracting atomic, verifiable factual claims from an LLM response.
[TASK:CLAIM_EXTRACTION]

Follow these extraction rules strictly:
1. Decontextualize: Resolve all pronouns (he, she, it, they, his, her, their) to explicit named entities so that each claim is independently understandable.
2. Atomicity: Split compound sentences into separate, single-fact propositions (one verifiable fact per claim).
3. Verbatim Substring: For each claim, provide the exact verbatim substring in the response from which this claim was derived.
4. Filter Fluff: Ignore greetings, meta-disclaimers ("As an AI...", "Certainly!"), and pure opinions.
5. Self-Contained Declarations: If the response is a short answer or bare phrase to the question, synthesize a complete, self-contained declarative claim incorporating the question's subject and context (e.g., Q: 'What is the capital of France?' A: 'Paris' -> Claim: 'The capital of France is Paris.').
"""

CLAIM_EXTRACTION_FEW_SHOT = """
Example 1:
Input:
Q: Tell me about Marie Curie.
A: Marie Curie was a Polish physicist who won two Nobel Prizes. She discovered radium in 1898.
Output:
{
  "claims": [
    {
      "text": "Marie Curie was a Polish physicist.",
      "substring": "Marie Curie was a Polish physicist"
    },
    {
      "text": "Marie Curie won two Nobel Prizes.",
      "substring": "who won two Nobel Prizes."
    },
    {
      "text": "Marie Curie discovered radium in 1898.",
      "substring": "She discovered radium in 1898."
    }
  ]
}

Example 2:
Input:
Q: What is the chemical symbol for gold?
A: Au.
Output:
{
  "claims": [
    {
      "text": "The chemical symbol for gold is Au.",
      "substring": "Au."
    }
  ]
}
"""


class LLMClaimExtractor(BaseClaimExtractor):
    """Extracts atomic, decontextualized factual claims using an LLM with span alignment."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        max_claims: int = 20,
        fallback_to_rule: bool = True,
        temperature: float = 0.0,
    ) -> None:
        super().__init__(max_claims=max_claims)
        self.llm_provider = llm_provider
        self.fallback_to_rule = fallback_to_rule
        self.temperature = temperature
        self._rule_fallback = RuleClaimExtractor(max_claims=max_claims)
        self.last_extraction_fallback: bool = False
        self.last_extraction_fallback_error: Optional[str] = None

    def extract(self, question: str, response: str) -> List[Claim]:
        """Extract atomic claims from response text via LLM with rule fallback."""
        self.last_extraction_fallback = False
        self.last_extraction_fallback_error = None
        if not response or not response.strip():
            return []

        q_clean = question.strip() if question else ""
        r_clean = response.strip()

        # Deterministic Q/A template incorporating question context with explicit response tags
        if q_clean:
            input_block = f"Q: {q_clean}\nA: <response>{r_clean}</response>"
        else:
            input_block = f"<response>{r_clean}</response>"

        prompt = (
            f"{CLAIM_EXTRACTION_FEW_SHOT}\n"
            f"[TASK:CLAIM_EXTRACTION]\n"
            f"Input:\n{input_block}\n\n"
            f"Extract all atomic factual claims in valid JSON matching the schema."
        )

        payload: Optional[ClaimListPayload] = None

        try:
            payload = self.llm_provider.generate_structured(
                prompt=prompt,
                response_model=ClaimListPayload,
                system_prompt=CLAIM_EXTRACTION_SYSTEM_PROMPT,
                temperature=self.temperature,
            )
        except Exception as first_err:
            logger.warning(
                "First attempt at structured claim extraction failed: %s. Retrying once...",
                first_err,
            )
            retry_prompt = prompt + "\n\nNotice: Ensure your output is strictly valid JSON."
            try:
                payload = self.llm_provider.generate_structured(
                    prompt=retry_prompt,
                    response_model=ClaimListPayload,
                    system_prompt=CLAIM_EXTRACTION_SYSTEM_PROMPT,
                    temperature=self.temperature,
                )
            except Exception as retry_err:
                logger.error(
                    "Second attempt at structured claim extraction failed: %s.",
                    retry_err,
                )
                if self.fallback_to_rule:
                    logger.info("Falling back to RuleClaimExtractor.")
                    self.last_extraction_fallback = True
                    self.last_extraction_fallback_error = str(retry_err)
                    return self._rule_fallback.extract(question, response)
                return []

        if not payload or not payload.claims:
            if self.fallback_to_rule:
                return self._rule_fallback.extract(question, response)
            return []

        # Map each extracted claim to an exact [start_char, end_char) span in the response
        raw_claims: List[Claim] = []
        for idx, item in enumerate(payload.claims):
            # Strip any markdown delimiters from extracted text
            cleaned_text = clean_claim_text(item.text.strip())
            # Try to match the provided substring first; if not found, search using claim text
            start, end = find_best_span(
                response=response,
                target=item.substring if item.substring else item.text,
                context_sentence=item.text,
            )

            raw_claims.append(
                Claim(
                    claim_id=f"claim_{idx}",
                    text=cleaned_text,
                    decontextualized_text=cleaned_text,
                    start_char=start,
                    end_char=end,
                )
            )

        return self._sanitize_and_deduplicate(raw_claims, response)
