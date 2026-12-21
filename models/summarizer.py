"""Transformer-based abstractive summarization (HuggingFace)."""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from models.checkpoints import SUMMARIZER, checkpoint

logger = logging.getLogger(__name__)


class SummarizationModel:
    def __init__(
        self,
        model_name: str,
        max_input_tokens: int = 1024,
        max_summary_tokens: int = 160,
        batch_size: int = 4,
        torch_dtype: str = "float32",
        num_beams: int = 2,
        min_summary_tokens: int = 12,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
    ) -> None:
        self.model_name = model_name
        self.max_input_tokens = max_input_tokens
        self.max_summary_tokens = max_summary_tokens
        self.batch_size = batch_size
        self.num_beams = max(1, int(num_beams))
        self.min_summary_tokens = int(min_summary_tokens)
        self.length_penalty = float(length_penalty)
        self.no_repeat_ngram_size = int(no_repeat_ngram_size)
        dtype = torch.float16 if torch_dtype == "float16" and torch.cuda.is_available() else torch.float32
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        directory = checkpoint(model_name, SUMMARIZER)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=False, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            directory, dtype=dtype, trust_remote_code=False, use_safetensors=True, local_files_only=True
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def summarize_batch(self, articles: list[str]) -> list[str]:
        """Generate summaries; resilient to batch failures (per-document fallback)."""
        results: list[str] = []
        for start in range(0, len(articles), self.batch_size):
            batch = articles[start : start + self.batch_size]
            try:
                results.extend(self._generate_for_batch(batch))
            except Exception as exc:
                logger.warning(
                    "Summarization batch start=%s size=%s failed (%s); falling back per document.",
                    start,
                    len(batch),
                    exc,
                )
                for art in batch:
                    try:
                        results.extend(self._generate_for_batch([art]))
                    except Exception as doc_exc:
                        logger.warning("Skipping document after failure: %s", doc_exc)
                        results.append("")
        return results

    def _generate_for_batch(self, batch: list[str]) -> list[str]:
        enc: dict[str, Any] = self.tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
            padding=True,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        gen_kw: dict[str, Any] = {
            "max_length": self.max_summary_tokens,
            "min_length": self.min_summary_tokens,
            "num_beams": self.num_beams,
            "length_penalty": self.length_penalty,
            "early_stopping": True,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
        }
        bos = getattr(self.model.config, "bos_token_id", None)
        if bos is None:
            bos = self.tokenizer.bos_token_id
        gen_kw["forced_bos_token_id"] = 0 if bos is None else bos
        out = self.model.generate(**enc, **gen_kw)
        decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        return [s.strip() for s in decoded]
