# Evaluation & Quality Review

### Evaluation & Quality Workflow

```mermaid
flowchart LR
    A["Held-out test split<br/>(100 articles, seed 42)"] --> B["Summarizer.summarize()<br/>509-token chunks + beam search"]
    B --> M{"Strategy?"}
    M -- "concatenate" --> J["Join chunk summaries"]
    M -- "map_reduce (default)" --> R["Reduce pass: summarize<br/>joined chunk notes"]
    J --> C["ROUGE metric<br/>ROUGE-1 / 2 / L / Lsum"]
    R --> C
    J --> D["quality_flags()<br/>• Repeated trigrams / dupes / numbers<br/>• Optional NLI scorer (--nli)"]
    R --> D
    E["configs/quality_cases.jsonl<br/>(4 curated cases incl. 2-chunk transit)"] --> B
    C --> F["JSON report + W&B metrics"]
    D --> F
    F --> G["Human review<br/>check names, numbers & claims"]
```

Always evaluate baseline and fine-tuned models on the **same held-out prepared test split** and input limit:

```sh
uv run --locked summarizer-evaluate --model google/flan-t5-base --output artifacts/evaluations/flan-base.json
uv run --locked summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
```

## Decoding Strategies (`--strategy`)

- **`map_reduce` (default):** Summarizes each 509-token chunk independently, then runs one final generation pass over the joined chunk notes to merge duplicate facts and drop off-topic details. Single-chunk articles skip the reduce pass.
- **`concatenate`:** Joins the chunk summaries directly (the earlier behavior), useful for A/B comparisons.

## Local NLI Factuality (`--nli`)

Pass `--nli` to score each summary sentence against the source article with a local NLI model (default: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, override with `--nli-model`). It downloads once from Hugging Face and runs on CUDA, MPS, or CPU with no extra Python dependencies or paid API calls.

## What the Report Contains

- **ROUGE:** ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum (with stemming).
- **Timing & chunks:** Total evaluation time, mean generation seconds per article, and chunk count per article.
- **Per-article `flags` and aggregate `quality_counts`:**
  - `articles_with_repeated_trigrams`: articles containing repeated 3-word phrases.
  - `articles_with_duplicate_sentences`: articles containing verbatim repeated sentences.
  - `articles_with_unsupported_numbers`: articles containing numbers absent from the source article.
  - `articles_with_nli_contradictions` (with `--nli`): articles where at least one summary sentence contradicts the source article.
  - `mean_entailment_ratio` (with `--nli`): mean fraction of summary sentences classified as `entailment` by the NLI model.

Reports contain generated predictions and reference highlights (not full source articles; use the example `id` to look up the article in the prepared split). Keep reports private if your source data is sensitive.

## Curated Quality Review

```sh
uv run --locked summarizer-quality --model artifacts/models/latest --strategy map_reduce --nli --output artifacts/evaluations/quality-review.json
```

`configs/quality_cases.jsonl` contains **four** human-review cases: `budget`, `medicine`, `election`, and a 532-token multi-chunk case (`transit`) that exercises cross-chunk concatenation. Inspect factuality, coverage, names, and numbers, and record notes in `human_review`.

> **Important:** ROUGE, NLI scores, and heuristic flags are signals, not proof of factuality. NLI models can miss subtle entity swaps or over-flag paraphrases, so human review is still required before model promotion.

## Verified Strategy Comparison (2026-12-13)

Evaluated `artifacts/models/latest` (the 1,000-article local MPS checkpoint) on the same 100 held-out CNN/DailyMail test articles and the 4 curated cases with `--nli` (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`):

| Metric | `concatenate` | `map_reduce` | Change |
|---|---:|---:|---:|
| ROUGE-1 | 0.3754 | 0.3832 | +0.0078 |
| ROUGE-2 | 0.1619 | 0.1604 | -0.0015 |
| ROUGE-L | 0.2484 | 0.2636 | +0.0151 |
| ROUGE-Lsum | 0.3119 | 0.3231 | +0.0111 |
| Articles w/ repeated trigrams | 33 | 2 | -31 |
| Articles w/ duplicate sentences | 0 | 0 | 0 |
| Articles w/ NLI contradictions | 20 | 12 | -8 |
| Mean NLI entailment ratio | 0.7959 | 0.8398 | +0.0439 |
| Mean generation time (sec/article) | 6.37 | 8.04 | +1.67 |
| Total wall time (sec, incl. NLI) | 901.99 | 891.54 | -10.45 |

On the curated cases, `map_reduce` removed the chunk-2 hallucination in `transit` (`"New York City plans to reopen the city's downtown plaza"`), raising its entailment ratio from `0.75` to `1.0`. In `election`, both strategies wrote `"Luis wins by six votes"` instead of Maya; the heuristic number flag missed it, while the NLI scorer flagged the sentence as a contradiction. W&B runs: `4ckb2ver` (`concatenate`) and `qjyfdgjo` (`map_reduce`).
