from typing import List
import logging

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMGenerator:
    """
    Handles loading and inference for an open-source LLM (FLAN-T5 family).
    """

    def __init__(self, model_name: str = "google/flan-t5-base") -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading tokenizer: %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        logger.info("Loading model: %s on %s", model_name, self.device)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def _build_prompt(self, question: str) -> str:
        return (
            "Answer the following question clearly and factually.\n"
            f"Question: {question}\n"
            "Answer:"
        )

    def generate_single_response(
        self,
        question: str,
        max_new_tokens: int = 96,
        temperature: float = 0.9,
        top_p: float = 0.95,
        do_sample: bool = True,
    ) -> str:
        """
        Generate a single response for a question.
        """
        try:
            prompt = self._build_prompt(question)

            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=1,
                repetition_penalty=1.1,
            )

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            return response if response else "No response generated."

        except Exception as exc:
            logger.exception("Error generating single response: %s", exc)
            return "Error: Failed to generate response."

    def generate_multiple_responses(
        self,
        question: str,
        n: int = 5,
        max_new_tokens: int = 96,
        temperature: float = 0.9,
        top_p: float = 0.95,
    ) -> List[str]:
        """
        Generate multiple distinct responses by sampling.
        """
        responses = []
        for _ in range(n):
            resp = self.generate_single_response(
                question=question,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
            )
            responses.append(resp)

        return responses