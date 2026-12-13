import time
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class InvalidInput(ValueError):
    """An input is empty or exceeds a configured service limit."""


class Summarizer:
    def __init__(self, model_path: str, max_input_tokens: int = 512, max_new_tokens: int = 128, num_beams: int = 4, no_repeat_ngram_size: int = 3, repetition_penalty: float = 1.2, strategy: str = "map_reduce"):
        if strategy not in ("concatenate", "map_reduce"):
            raise ValueError("strategy must be 'concatenate' or 'map_reduce'")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.max_input_tokens, self.max_new_tokens, self.num_beams = max_input_tokens, max_new_tokens, num_beams
        self.no_repeat_ngram_size, self.repetition_penalty = no_repeat_ngram_size, repetition_penalty
        self.strategy = strategy
        self.prefix = "summarize: " if self.model.config.model_type in ("t5", "mt5") else ""
        self.prefix_ids = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.chunk_size = max_input_tokens - len(self.prefix_ids) - self.tokenizer.num_special_tokens_to_add(pair=False)
        if self.chunk_size < 1:
            raise ValueError("max_input_tokens is too small for the prompt and special tokens")

    def _generate(self, token_ids: list[int]) -> str:
        encoded = self.tokenizer.prepare_for_model(self.prefix_ids + token_ids[:self.chunk_size], add_special_tokens=True, return_tensors="pt", return_token_type_ids=False)
        for key, value in encoded.items():
            if value.ndim == 1:
                encoded[key] = value.unsqueeze(0)
        output = self.model.generate(**encoded.to(self.device), max_new_tokens=self.max_new_tokens, num_beams=self.num_beams, no_repeat_ngram_size=self.no_repeat_ngram_size, repetition_penalty=self.repetition_penalty)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()

    def summarize(self, text: str) -> dict:
        if not text or not text.strip():
            raise InvalidInput("Text must not be empty")
        # Encode without truncation and partition IDs: every source token is processed once.
        token_ids = self.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        if not token_ids:
            raise InvalidInput("Text has no tokens")
        chunks = [token_ids[i:i + self.chunk_size] for i in range(0, len(token_ids), self.chunk_size)]
        if len(chunks) > 256:
            raise InvalidInput("Input exceeds the maximum of 256 chunks")
        start = time.perf_counter()
        with torch.inference_mode():
            summaries = [self._generate(chunk) for chunk in chunks]
            non_empty = [s for s in summaries if s]
            if self.strategy == "map_reduce" and len(non_empty) > 1:
                combined_ids = self.tokenizer.encode(" ".join(non_empty), add_special_tokens=False, truncation=False, verbose=False)
                summary = self._generate(combined_ids) if combined_ids else " ".join(non_empty)
            else:
                summary = " ".join(non_empty)
        return {"summary": summary, "input_tokens": len(token_ids), "chunk_count": len(chunks), "generation_seconds": round(time.perf_counter() - start, 4), "strategy": self.strategy}
