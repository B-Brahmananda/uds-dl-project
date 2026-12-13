from types import SimpleNamespace
import pytest
import torch
from transformers import BatchEncoding
from summarizer.training.nli import NLIScorer


class FakeNLITokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, text_pair, **kwargs):
        self.calls.append((text, text_pair, kwargs))
        return BatchEncoding({"input_ids": torch.zeros((len(text_pair), 8), dtype=torch.long)})


class FakeNLIModel:
    config = SimpleNamespace(id2label={0: "contradiction", 1: "neutral", 2: "entailment"})

    def __init__(self):
        self.calls = 0

    def to(self, device): return self
    def eval(self): return self

    def __call__(self, input_ids, **kwargs):
        self.calls += 1
        batch = input_ids.shape[0]
        rows = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
        return SimpleNamespace(logits=torch.tensor(rows[:batch]))


def test_nli_scorer_uses_config_label_order_and_sentence_splitting(monkeypatch):
    tok, model = FakeNLITokenizer(), FakeNLIModel()
    monkeypatch.setattr("summarizer.training.nli.AutoTokenizer.from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr("summarizer.training.nli.AutoModelForSequenceClassification.from_pretrained", lambda *a, **k: model)

    scorer = NLIScorer()
    article = "Maya received 63 votes and Luis received 57."
    summary = "Maya won with 57 votes. The airport will reopen. She received 63 votes."
    result = scorer.score(article, summary)

    assert result["total_sentences"] == 3
    assert result["entailed"] == 1
    assert result["entailment_ratio"] == pytest.approx(1 / 3, abs=1e-3)
    assert result["contradictions"] == ["Maya won with 57 votes."]
    assert result["unsupported"] == ["The airport will reopen."]
    premises, hypotheses, kwargs = tok.calls[0]
    assert premises == [article] * 3
    assert hypotheses == ["Maya won with 57 votes.", "The airport will reopen.", "She received 63 votes."]
    assert kwargs["truncation"] is True


def test_nli_scorer_empty_summary_does_not_run_model(monkeypatch):
    tok, model = FakeNLITokenizer(), FakeNLIModel()
    monkeypatch.setattr("summarizer.training.nli.AutoTokenizer.from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr("summarizer.training.nli.AutoModelForSequenceClassification.from_pretrained", lambda *a, **k: model)

    scorer = NLIScorer()
    result = scorer.score("An article.", "  ")
    assert result == {"entailment_ratio": 0.0, "total_sentences": 0, "entailed": 0, "contradictions": [], "unsupported": []}
    assert tok.calls == []
