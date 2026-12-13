from types import SimpleNamespace
import pytest
import torch
from transformers import BatchEncoding
from summarizer.inference import predictor

class Tokenizer:
    def encode(self, text, **kwargs):
        return [99] if text == 'summarize: ' else list(range(1, int(text) + 1))
    def num_special_tokens_to_add(self, pair=False): return 1
    def prepare_for_model(self, ids, **kwargs):
        return BatchEncoding({'input_ids': torch.tensor(ids + [0])})
    def decode(self, ids, **kwargs): return 'summary'

class Model:
    config = SimpleNamespace(model_type='t5')
    def __init__(self): self.inputs = []; self.kwargs = []
    def to(self, device): return self
    def eval(self): return self
    def generate(self, input_ids, **kwargs):
        self.inputs.append(input_ids[0].tolist())
        self.kwargs.append(kwargs)
        return torch.tensor([[1]])


class MapReduceTokenizer:
    def encode(self, text, **kwargs):
        if text == 'summarize: ':
            return [99]
        if text.startswith('digits:'):
            return [int(t) for t in text.removeprefix('digits:').split(',')]
        return [100 + (ord(c) % 50) for c in text]

    def num_special_tokens_to_add(self, pair=False):
        return 1

    def prepare_for_model(self, ids, **kwargs):
        return BatchEncoding({'input_ids': torch.tensor(ids + [0])})

    def decode(self, ids, **kwargs):
        return {201: 'First chunk.', 202: 'Second chunk.', 203: 'Combined summary.'}[int(ids[0])]


class MapReduceModel:
    config = SimpleNamespace(model_type='t5')

    def __init__(self):
        self.inputs = []

    def to(self, device): return self
    def eval(self): return self

    def generate(self, input_ids, **kwargs):
        self.inputs.append(input_ids[0].tolist())
        return torch.tensor([[200 + len(self.inputs)]])


def _patch(monkeypatch, tokenizer, model):
    monkeypatch.setattr(predictor.AutoTokenizer, 'from_pretrained', lambda *a, **k: tokenizer)
    monkeypatch.setattr(predictor.AutoModelForSeq2SeqLM, 'from_pretrained', lambda *a, **k: model)


def test_long_input_covers_all_tokens_without_exceeding_limit(monkeypatch):
    model = Model()
    _patch(monkeypatch, Tokenizer(), model)
    summarizer = predictor.Summarizer('test', max_input_tokens=5, strategy='concatenate')
    result = summarizer.summarize('8')
    assert result['chunk_count'] == 3
    assert result['input_tokens'] == 8
    assert result['summary'] == 'summary summary summary'
    assert result['strategy'] == 'concatenate'
    assert model.inputs == [[99, 1, 2, 3, 0], [99, 4, 5, 6, 0], [99, 7, 8, 0]]
    assert all(k['no_repeat_ngram_size'] == 3 and k['repetition_penalty'] == 1.2 for k in model.kwargs)
    with pytest.raises(predictor.InvalidInput): summarizer.summarize(' ')


def test_map_reduce_combines_chunk_summaries_in_one_reduce_call(monkeypatch):
    tok, model = MapReduceTokenizer(), MapReduceModel()
    _patch(monkeypatch, tok, model)
    summarizer = predictor.Summarizer('test', max_input_tokens=6)
    result = summarizer.summarize('digits:1,2,3,4,5,6,7,8')

    assert result['chunk_count'] == 2
    assert result['strategy'] == 'map_reduce'
    assert result['summary'] == 'Combined summary.'
    assert len(model.inputs) == 3
    assert model.inputs[0] == [99, 1, 2, 3, 4, 0]
    assert model.inputs[1] == [99, 5, 6, 7, 8, 0]
    expected_reduce = [99] + tok.encode('First chunk. Second chunk.')[:4] + [0]
    assert model.inputs[2] == expected_reduce


def test_map_reduce_skips_reduce_for_single_chunk(monkeypatch):
    tok, model = MapReduceTokenizer(), MapReduceModel()
    _patch(monkeypatch, tok, model)
    summarizer = predictor.Summarizer('test', max_input_tokens=6)
    result = summarizer.summarize('digits:1,2,3')

    assert result['chunk_count'] == 1
    assert result['summary'] == 'First chunk.'
    assert len(model.inputs) == 1


def test_map_reduce_truncates_reduce_input_to_token_budget(monkeypatch):
    tok, model = MapReduceTokenizer(), MapReduceModel()
    _patch(monkeypatch, tok, model)
    summarizer = predictor.Summarizer('test', max_input_tokens=5)
    summarizer.summarize('digits:1,2,3,4,5,6')

    assert len(model.inputs) == 3
    expected_reduce = [99] + tok.encode('First chunk. Second chunk.')[:3] + [0]
    assert model.inputs[-1] == expected_reduce
    assert len(model.inputs[-1]) == 5


def test_unknown_strategy_rejected(monkeypatch):
    _patch(monkeypatch, Tokenizer(), Model())
    with pytest.raises(ValueError, match='strategy'):
        predictor.Summarizer('test', strategy='bogus')
