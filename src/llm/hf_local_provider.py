"""Local HuggingFace model provider for offline/local execution."""

from __future__ import annotations

import os
from typing import List, Optional
from src.llm.base import BaseLLMProvider


class HFLocalProvider(BaseLLMProvider):
    """LLM provider backed by local HuggingFace text-generation pipeline."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "HF_MODEL_NAME", "meta-llama/Llama-3.2-1B-Instruct"
        )
        self.device = device or os.getenv("HF_DEVICE", "cpu")
        self._pipeline = None
        self._tokenizer = None
        self.last_token_usage = None

    def _get_pipeline(self):
        if self._pipeline is None:
            try:
                import torch
                from transformers import AutoTokenizer, pipeline
            except ImportError as e:
                raise ImportError(
                    "transformers and torch are required for HFLocalProvider. "
                    "Install them with `pip install transformers torch`."
                ) from e

            device_idx = 0 if self.device == "cuda" and torch.cuda.is_available() else -1
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                tokenizer=self._tokenizer,
                device=device_idx,
                torch_dtype=torch.float32 if device_idx == -1 else torch.float16,
            )
        return self._pipeline

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        pipe = self._get_pipeline()
        tokenizer = pipe.tokenizer

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Fallback if no chat template defined
            parts = [f"System: {system_prompt}\n" if system_prompt else ""]
            parts.append(f"User: {prompt}\nAssistant: ")
            formatted_prompt = "".join(parts)

        do_sample = temperature > 0.0
        outputs = pipe(
            formatted_prompt,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-4) if do_sample else None,
            return_full_text=False,
        )
        gen_text = outputs[0]["generated_text"].strip()
        try:
            p_toks = len(tokenizer.encode(formatted_prompt))
            c_toks = len(tokenizer.encode(gen_text))
            self.last_token_usage = {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
            }
        except Exception:
            self.last_token_usage = None
        return gen_text

    def generate_samples(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
    ) -> List[str]:
        samples: List[str] = []
        tot_prompt = 0
        tot_completion = 0
        has_usage = False
        for _ in range(n):
            out = self.generate(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            samples.append(out)
            u = self.last_token_usage
            if isinstance(u, dict):
                has_usage = True
                tot_prompt += int(u.get("prompt_tokens", 0))
                tot_completion += int(u.get("completion_tokens", 0))

        if has_usage:
            self.last_token_usage = {
                "prompt_tokens": tot_prompt,
                "completion_tokens": tot_completion,
            }
        else:
            self.last_token_usage = None
        return samples
