"""Local NLI-based factuality scoring for generated summaries."""
import re
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class NLIScorer:
    def __init__(self, model_name: str = DEFAULT_NLI_MODEL, max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device).eval()
        self.label_map = {int(idx): label.lower() for idx, label in self._model.config.id2label.items()}

    @torch.inference_mode()
    def score(self, article: str, summary: str) -> dict:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", summary.strip()) if s.strip()]
        if not sentences:
            return {"entailment_ratio": 0.0, "total_sentences": 0, "entailed": 0, "contradictions": [], "unsupported": []}
        self._load()
        encoded = self._tokenizer(
            text=[article] * len(sentences),
            text_pair=sentences,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        logits = self._model(**encoded).logits
        labels = [self.label_map[int(idx)] for idx in logits.argmax(dim=-1)]
        entailed = sum(label == "entailment" for label in labels)
        return {
            "entailment_ratio": round(entailed / len(sentences), 4),
            "total_sentences": len(sentences),
            "entailed": entailed,
            "contradictions": [s for s, label in zip(sentences, labels) if label == "contradiction"],
            "unsupported": [s for s, label in zip(sentences, labels) if label == "neutral"],
        }
