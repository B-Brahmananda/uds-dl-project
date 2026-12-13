import argparse
import json
import time
from pathlib import Path
import evaluate
import torch
from datasets import load_from_disk
from summarizer.inference.predictor import InvalidInput, Summarizer
from summarizer.observability import observed
from summarizer.training.nli import DEFAULT_NLI_MODEL, NLIScorer
from summarizer.training.quality import quality_flags
from summarizer.training.tracking import wandb_enabled
import logfire


@observed("model evaluation")
def main():
    p = argparse.ArgumentParser(description="Evaluate a seq2seq model on a held-out split")
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/prepared/cnn_dailymail")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--output", default="artifacts/evaluations/results.json")
    p.add_argument("--max-input-tokens", type=int, default=512)
    p.add_argument("--strategy", choices=["concatenate", "map_reduce"], default="map_reduce")
    p.add_argument("--nli", action="store_true", help="Score sentence-level NLI entailment locally")
    p.add_argument("--nli-model", default=DEFAULT_NLI_MODEL)
    args = p.parse_args()
    if args.limit <= 0:
        p.error("--limit must be positive")
    dataset = load_from_disk(args.data)[args.split].select(range(min(args.limit, len(load_from_disk(args.data)[args.split]))))
    model = Summarizer(args.model, max_input_tokens=args.max_input_tokens, strategy=args.strategy)
    nli_scorer = NLIScorer(args.nli_model) if args.nli else None
    metric = evaluate.load("rouge")
    results, skipped = [], 0
    start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for row in dataset:
        try:
            prediction = model.summarize(row["article"])
        except InvalidInput:
            skipped += 1
            continue
        metric.add(prediction=prediction["summary"], reference=row["highlights"])
        flags = quality_flags(row["article"], prediction["summary"], nli_scorer=nli_scorer)
        results.append({"id": row.get("id"), "summary": prediction["summary"], "reference": row["highlights"], "generation_seconds": prediction["generation_seconds"], "chunk_count": prediction["chunk_count"], "flags": flags})
    if not results:
        raise ValueError("No examples fit the configured input limit")
    quality_counts = {"articles_with_repeated_trigrams": sum(r["flags"]["repeated_trigram_occurrences"] > 0 for r in results), "articles_with_duplicate_sentences": sum(r["flags"]["duplicate_sentences"] > 0 for r in results), "articles_with_unsupported_numbers": sum(bool(r["flags"]["numbers_absent_from_source"]) for r in results)}
    if args.nli:
        quality_counts["articles_with_nli_contradictions"] = sum(bool(r["flags"]["nli"]["contradictions"]) for r in results)
        quality_counts["mean_entailment_ratio"] = round(sum(r["flags"]["nli"]["entailment_ratio"] for r in results) / len(results), 4)
    report = {"model": args.model, "strategy": args.strategy, "nli_enabled": args.nli, "split": args.split, "evaluated": len(results), "skipped_invalid": skipped, "rouge": metric.compute(use_stemmer=True), "quality_counts": quality_counts, "total_seconds": time.perf_counter() - start, "mean_generation_seconds": sum(r["generation_seconds"] for r in results)/len(results), "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None, "predictions": results}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    if wandb_enabled():
        import wandb
        with wandb.init(job_type="evaluation", config={"model": args.model, "strategy": args.strategy, "nli": args.nli, "split": args.split, "max_input_tokens": args.max_input_tokens}) as run:
            run.log({**{f"eval/{key}": value for key, value in report["rouge"].items()}, **{f"eval/{key}": value for key, value in quality_counts.items()}, "eval/evaluated": len(results), "eval/skipped_invalid": skipped, "eval/mean_generation_seconds": report["mean_generation_seconds"]})
    logfire.info("Evaluation completed", evaluated=len(results), skipped_invalid=skipped, rouge=report["rouge"], quality_counts=quality_counts, total_seconds=report["total_seconds"], mean_generation_seconds=report["mean_generation_seconds"])
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))

if __name__ == "__main__":
    main()
