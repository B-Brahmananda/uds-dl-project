# Map-Reduce Summarization & Local NLI Factuality Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce cross-chunk repetition/hallucination with a map-reduce decoding strategy and add a zero-new-dependency local NLI factuality metric, then measure before/after on 100 test articles and 4 curated cases.

**Architecture:** Extend `Summarizer` with a `strategy` option (`"concatenate"` or `"map_reduce"`). In `"map_reduce"`, single-chunk articles skip the reduce pass; multi-chunk articles summarize each chunk, then pass the joined chunk summaries through FLAN-T5 once more (`"summarize: "` prefix) to produce one coherent final summary. Add an isolated `NLIScorer` wrapping a standard `AutoModelForSequenceClassification` NLI checkpoint (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) and expose it as an opt-in `--nli` flag in evaluation and quality CLIs so heuristic-only unit tests stay fast and offline.

**Tech Stack:** Python 3.12, PyTorch, Hugging Face `transformers` / `datasets` / `evaluate`, FastAPI, pytest, `uv`.

**Spec:** User-approved design in this session: map-reduce chunk summarization in `predictor.py` + local NLI entailment/contradiction scoring in `quality.py`, verified by a before/after run on 100 CNN/DailyMail test articles and the 4 curated cases in `configs/quality_cases.jsonl`.

## Global Constraints

- Worktree: `/Users/sourangshupal/orca/workspaces/uds-dl-project/pilotfish` (branch `deployment/aws`). Preserve untracked user files (`.DS_Store`, `notebooks/colab_summarizer_training_output.ipynb`).
- No new runtime dependencies: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` loads via `AutoModelForSequenceClassification` (already in `transformers>=4.51,<5`).
- Git commits (only when the user asks): author `Sourangshu Paul <14earcs0158@aryacollege.in>`; never mention AI assistants.
- Do not print or commit `.env` contents.
- Existing heuristic keys in `quality_flags()` and response keys in `Summarizer.summarize()` must remain backward compatible.

## Review Focus

- **Short articles (1 chunk):** must not incur a redundant reduce generation call (test: `test_map_reduce_skips_reduce_for_single_chunk`).
- **Many-chunk articles (up to 256 chunks):** joined chunk summaries must be token-truncated to `self.chunk_size` before the reduce pass so the reduce input never exceeds `max_input_tokens` (test: `test_map_reduce_truncates_reduce_input_to_token_budget`).
- **API response compatibility:** `SummarizeResponse` must accept both updated predictors and existing `FakePredictor` mocks lacking `strategy` (test: `tests/test_api.py`).
- **Empty / whitespace summary in NLI:** must return `entailment_ratio = 0.0` without calling the model (test: `test_nli_scorer_empty_summary`).
- **NLI label ordering:** HF checkpoints differ in label index order; map via `model.config.id2label` (lowercased) rather than hardcoded indices (test: `test_nli_scorer_uses_config_label_order`).

---

### Task 1: Map-Reduce Decoding in `Summarizer` & API Wiring

**Files:**
- Modify: `src/summarizer/inference/predictor.py`
- Modify: `src/summarizer/inference/schemas.py`
- Modify: `src/summarizer/inference/api.py`
- Modify: `configs/inference.yaml`
- Test: `tests/test_long_input.py`

**Interfaces:**
- Consumes: existing `Summarizer` tokenizer/model device selection.
- Produces: `Summarizer(model_path, ..., strategy: str = "map_reduce")`; `summarize(text) -> dict` returns `{summary, input_tokens, chunk_count, generation_seconds, strategy}`.

- [ ] **Step 1: Update/extend failing tests in `tests/test_long_input.py`**

Keep the existing multi-chunk coverage test by passing `strategy="concatenate"`. Add:
```python
def test_map_reduce_combines_chunk_summaries_in_one_reduce_call(monkeypatch):
    # 2 chunks -> 2 map calls + 1 reduce call; reduce input starts with summarize: prefix
    # and contains both map outputs; final summary equals the reduce output only.
    ...

def test_map_reduce_skips_reduce_for_single_chunk(monkeypatch):
    # 1 chunk -> exactly 1 generate call; summary is the single chunk summary.
    ...

def test_map_reduce_truncates_reduce_input_to_token_budget(monkeypatch):
    # Very long chunk summaries are truncated to summarizer.chunk_size tokens (+ prefix + special).
    ...

def test_unknown_strategy_rejected(monkeypatch):
    with pytest.raises(ValueError, match="strategy"):
        predictor.Summarizer("test", strategy="bogus")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --locked --extra dev pytest -q tests/test_long_input.py`
Expected: FAIL (`TypeError: Summarizer.__init__() got an unexpected keyword argument 'strategy'`).

- [ ] **Step 3: Implement `strategy` in `predictor.py`, schema, config, and API**

- `Summarizer.__init__`: accept `strategy: str = "map_reduce"`; raise `ValueError("strategy must be 'concatenate' or 'map_reduce'")` if invalid.
- Extract `_generate(self, token_ids: list[int]) -> str` running `prepare_for_model(self.prefix_ids + token_ids[:self.chunk_size], ...)`, 1D→2D unsqueeze, `.to(self.device)`, `model.generate(...)`, and decode `.strip()`.
- In `summarize()`:
  - Compute `chunk_summaries` via `_generate` for each chunk.
  - If `self.strategy == "map_reduce" and len(chunk_summaries) > 1`: join non-empty chunk summaries with `" "`, encode without special tokens (`verbose=False`), truncate to `self.chunk_size`, and run one final `_generate` call.
  - Else join non-empty summaries with `" "`.
  - Include `"strategy": self.strategy` in the returned dict.
- `schemas.py`: add `strategy: str = "concatenate"` to `SummarizeResponse` (default preserves `FakePredictor` compatibility).
- `configs/inference.yaml`: add `strategy: map_reduce`.
- `api.py`: pass `cfg.get("strategy", "map_reduce")` as keyword arg `strategy=...` to `Summarizer(...)` (keyword args keep `FakePredictor(*args, **kwargs)` mocks working).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --locked --extra dev pytest -q tests/test_long_input.py tests/test_api.py`
Expected: all pass.

---

### Task 2: Local NLI Factuality Scorer

**Files:**
- Create: `src/summarizer/training/nli.py`
- Test: `tests/test_nli.py`

**Interfaces:**
- Consumes: HF `AutoTokenizer` / `AutoModelForSequenceClassification`.
- Produces: `NLIScorer(model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", max_length: int = 512)` and `NLIScorer.score(article: str, summary: str) -> dict` returning:
  `{"entailment_ratio": float, "total_sentences": int, "entailed": int, "contradictions": list[str], "unsupported": list[str]}`.

- [ ] **Step 1: Write failing tests in `tests/test_nli.py`**

Use a fake tokenizer and model with non-alphabetical `id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}`:
- `test_nli_scorer_uses_config_label_order_and_sentence_splitting`: 3 sentences → 1 entailment, 1 contradiction, 1 neutral → `entailment_ratio == 1/3`, exact sentence lists in `contradictions` and `unsupported`; tokenizer called with `text=article`, `text_pair=sentence`, `truncation=True`.
- `test_nli_scorer_empty_summary`: `" "` summary → `entailment_ratio == 0.0`, `total_sentences == 0`, model `forward` not called.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --locked --extra dev pytest -q tests/test_nli.py`
Expected: FAIL (`ModuleNotFoundError: No module named 'summarizer.training.nli'`).

- [ ] **Step 3: Implement `NLIScorer` in `src/summarizer/training/nli.py`**

- Lazy-load tokenizer/model on first `score()` call onto `cuda` → `mps` → `cpu`, `model.eval()`.
- Build `self.label_map = {idx: label.lower() for idx, label in model.config.id2label.items()}`.
- Split summary sentences via `re.split(r"(?<=[.!?])\s+", summary.strip())` filtering blanks.
- Batch tokenize `[(article, sentence) for sentence in sentences]` with `truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"`.
- Under `torch.inference_mode()`, compute softmax probabilities, argmax label per sentence, populate result dict.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --locked --extra dev pytest -q tests/test_nli.py`
Expected: all pass.

---

### Task 3: Wire NLI & Strategy Flags into Quality and Evaluation CLIs

**Files:**
- Modify: `src/summarizer/training/quality.py`
- Modify: `src/summarizer/training/metrics.py`
- Test: `tests/test_quality.py`

**Interfaces:**
- Consumes: `Summarizer(..., strategy=...)` (Task 1), `NLIScorer` / `NLIScorer.score` (Task 2).
- Produces: `quality_flags(article, summary, nli_scorer=None) -> dict` (adds `"nli"` key only when `nli_scorer` is given); `--strategy`, `--nli`, `--nli-model` CLI flags on `summarizer-evaluate` and `summarizer-quality`.

- [ ] **Step 1: Write failing tests in `tests/test_quality.py`**

- `test_quality_flags_without_nli_unchanged`: existing assertions hold; `"nli" not in flags`.
- `test_quality_flags_attaches_nli_result`: pass a stub scorer with `score(article, summary)` returning a fixed dict; assert `flags["nli"] == expected_dict`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --locked --extra dev pytest -q tests/test_quality.py`
Expected: FAIL (`TypeError: quality_flags() got an unexpected keyword argument 'nli_scorer'`).

- [ ] **Step 3: Implement CLI wiring**

- `quality.py`: add optional `nli_scorer=None` parameter to `quality_flags()`. Add `--strategy` (default `"map_reduce"`), `--nli` (`action="store_true"`), and `--nli-model` to `main()`. Include `nli_contradiction_flagged` and `mean_entailment_ratio` in logged counts when `--nli` is enabled.
- `metrics.py`: add `--strategy` (default `"map_reduce"`), `--nli`, and `--nli-model` to `main()`. Pass `strategy=args.strategy` to `Summarizer`. When `--nli` is set, compute NLI per prediction and add `articles_with_nli_contradictions` and `mean_entailment_ratio` to `quality_counts`.

- [ ] **Step 4: Run full test suite and lock check**

Run: `uv run --locked --extra dev --extra ui pytest -q && uv lock --check`
Expected: all tests pass; lock unchanged.

---

### Task 4: Before/After Evaluation (100 Test Articles + 4 Curated Cases)

**Files:**
- Create (ignored artifacts): `artifacts/evaluations/compare-concatenate.json`, `artifacts/evaluations/compare-map-reduce.json`, `artifacts/evaluations/quality-concatenate.json`, `artifacts/evaluations/quality-map-reduce.json`
- Modify: `docs/evaluation.md`, `AGENTS.md`

- [ ] **Step 1: Run baseline (`concatenate`) evaluation with NLI on MPS**

Run: `uv run summarizer-evaluate --model artifacts/models/latest --strategy concatenate --nli --output artifacts/evaluations/compare-concatenate.json`

- [ ] **Step 2: Run `map_reduce` evaluation with NLI on MPS**

Run: `uv run summarizer-evaluate --model artifacts/models/latest --strategy map_reduce --nli --output artifacts/evaluations/compare-map-reduce.json`

- [ ] **Step 3: Run curated quality checks for both strategies**

Run: `uv run summarizer-quality --strategy concatenate --nli --output artifacts/evaluations/quality-concatenate.json`
Run: `uv run summarizer-quality --strategy map_reduce --nli --output artifacts/evaluations/quality-map-reduce.json`

- [ ] **Step 4: Compare results & update docs**

Compare ROUGE-1/2/L/Lsum, repeated trigrams, duplicate sentences, NLI entailment ratio, NLI contradictions, and latency. Inspect the 4 curated cases (especially `transit`) for cross-chunk hallucination/repetition. Document the new flags and measured results in `docs/evaluation.md` and update `AGENTS.md`.
