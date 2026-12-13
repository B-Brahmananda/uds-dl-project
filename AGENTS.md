# Agent handoff: local-first news summarizer

This file is persistent project context for coding agents. Inspect the current tree,
`git status`, and relevant documentation before acting; this handoff records a snapshot,
not a substitute for current evidence. Preserve existing user changes. Do not print,
commit, or ask the user to paste credentials into chat.

## Documentation map

Canonical guides live in `docs/`: `docs/README.md` (index), `docs/PROJECT.md`
(architecture & design decisions), `docs/LOCAL_SETUP.md` (local `uv`/Streamlit/Docker),
`docs/AWS.md` (from-scratch AWS/SageMaker setup & cleanup), `docs/GOOGLE_COLAB.md`
(Colab notebook + hosted Colab MCP setup), and `docs/TROUBLESHOOTING.md`.

## Verified Google Colab L4 run (2026-12-12)

`notebooks/colab_summarizer_training.ipynb` (24 cells) was executed end to end on a
Colab Pro NVIDIA L4 runtime via Google's hosted Colab MCP endpoint
(`https://colaboratory.googleapis.com/mcp`, quota project `united-watch-460704-d4`).
Kimi Code connects through a stdio-to-HTTP proxy at `~/.kimi-code/bin/colab-mcp-proxy.py`
that refreshes the OAuth token from the macOS Keyring (`google-colab-cli`).
- Fixes made during live testing: Cell 10 unsqueezes 1D `prepare_for_model` tensors
  to `(1, seq_len)` for T5; Cell 12 casts ROUGE values to Python `float` for JSON export.
- Environment: Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 4.57.6, Datasets 4.8.5.
  L4 auto-selected BF16 + TF32, batch_size=4, grad_accum=2.
- Results: baseline ROUGE-1 0.3799 / ROUGE-Lsum 0.3184; fine-tuned (2k random-window)
  ROUGE-1 0.3698 / ROUGE-Lsum 0.3095; repeated-trigram articles 36 -> 34; duplicate
  sentences 0. Training took 143s (13.99 samples/sec), train_loss 2.3101, eval_loss 1.9674.
- Model and model card published publicly at
  `https://huggingface.co/paulvision/flan-t5-cnn-dailymail`; fresh Hub download and
  inference verified. W&B run: `uds-summarizer-colab/runs/88xu9sxn`.
- Note: MCP `execute_code` HTTP streams drop around 300s on long cells (e.g. the
  100-article evaluation), but the kernel continues and finishes in the background.
  The test runtime was deleted after the run.

## Map-reduce decoding & local NLI factuality (2026-12-13)

- Added `strategy="map_reduce"` (default) to `Summarizer`, `configs/inference.yaml`,
  `summarizer-evaluate`, and `summarizer-quality`; `"concatenate"` preserves the
  previous chunk-joining behavior. Single-chunk articles skip the reduce pass.
- Added `src/summarizer/training/nli.py` (`NLIScorer`, default
  `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) with opt-in `--nli` flags in both
  CLIs; no new dependencies. 33 tests pass.
- Verified on 100 held-out articles + 4 curated cases with local 1k model on MPS:
  repeated-trigram articles 33 -> 2, NLI-contradiction articles 20 -> 12, mean NLI
  entailment 0.7959 -> 0.8398, ROUGE-Lsum 0.3119 -> 0.3231, mean generation
  6.37s -> 8.04s/article (total wall time 902s -> 892s). Map-reduce removed the
  `transit` chunk-2 hallucination; NLI caught the `election` winner swap.
  W&B runs: `4ckb2ver` (concatenate), `qjyfdgjo` (map_reduce).

## Verified AWS smoke pipeline (2026-12-10)

The 1,000-article cloud loop is verified end to end on `deployment/aws`:
- Secrets: AWS Secrets Manager `uds-summarizer/training-credentials` (`us-east-1`) and
  GitHub Actions secrets hold `HF_TOKEN`, `WANDB_API_KEY`, and `LOGFIRE_TOKEN`.
  `TRAINING_SECRET_ARN` is configured as a GitHub variable.
- Data: `s3://sagemaker-us-east-1-685057748560/uds-summarizer/datasets/run-48505474278-1/`
  (1,000 train / 100 validation / 100 test, seed 42).
- Training: job `uds-48511912651-1` (workflow run `48511912651`) on one `ml.g5.xlarge`
  with a 3,600s cap used 356 billable seconds (~$0.14). Commit `d492b34` switched CUDA
  training from FP16 to BF16 (FLAN-T5 overflowed in FP16 with NaN loss) and added a
  non-finite loss guard. `train_loss` 1.9958, `eval_loss` 1.6411; W&B/Logfire secret
  bootstrap succeeded in the container.
- Evaluation: workflow run `48513373845` evaluated 100 test examples on CPU in 27m31s.
  ROUGE-1 0.3378, ROUGE-2 0.1467, ROUGE-L 0.2277, ROUGE-Lsum 0.2859; mean generation
  15.32s/article. Reports are under
  `s3://sagemaker-us-east-1-685057748560/uds-summarizer/jobs/uds-48511912651-1/evaluation/`.
  Sample outputs still show severe cross-chunk repetition (`to have to have to...`).
- Workflow fixes: `3099ec7` allowed hyphens in the Secrets Manager ARN suffix,
  `e461222` fixed the training status polling loop, and `0eb2daf` set the default AWS
  region for `secret_bootstrap.py` (SageMaker containers do not set `AWS_REGION`).
- Cleanup pending: stale ECR digests (`edaccef4...`, `27cb2879...`) and the NaN model
  from job `uds-48508891415-1` remain in AWS and incur storage charges. No inference
  endpoint has been deployed.

## Verified 2,000-sample benchmark and quality fixes (2026-12-11)

- Quality audit of the 1k run found repeated trigrams in 66/100 test articles and
  duplicate sentences in 20/100; the original 3 single-chunk quality cases missed it.
- Commit `b33a52b` added `no_repeat_ngram_size=3` and `repetition_penalty=1.2` to
  inference, duplicate-sentence flags, per-article/aggregate quality counts in
  `summarizer-evaluate`, and a multi-chunk `transit` case in `quality_cases.jsonl`.
- Commit `766a732` replaced first-512-token training truncation with deterministic
  random windows (`select_window`) and configured 2,000 train / 100 val / 100 test
  with `batch_size=4`, `gradient_accumulation_steps=2`.
- Training job `uds-48723138629-1` (image `sha256:f7b22865...`, dataset
  `datasets/run-48720645106-1/`) reached 16.49 samples/sec (2.6x faster than the
  1k batch-1 run), using 315 billable seconds (~$0.12); `train_loss` 2.3068,
  `eval_loss` 1.9657 (random middle/end windows are harder than lead paragraphs).
- Evaluation `48724593361`: ROUGE-1 0.3691, ROUGE-2 0.1567, ROUGE-L 0.2429,
  ROUGE-Lsum 0.3073. Duplicate sentences dropped to 0/100; repeated-trigram articles
  dropped to 36/100 (median 2 extra trigrams, mostly cross-chunk restatement).
  Reports: `s3://sagemaker-us-east-1-685057748560/uds-summarizer/jobs/uds-48723138629-1/evaluation/`.
- Known limitation: independent chunk summarization still hallucinates on
  context-poor middle chunks (e.g. the 2-chunk `transit` case) and mildly repeats
  facts across chunks. A context-aware or hierarchical (map-reduce) summarization
  design is the next quality lever before scaling to 50k/100k articles.
- CI note: `ci.yml`'s `training-image` job duplicates the build in
  `publish-training.yml` and was slow pulling the ~6 GB PyTorch base image on GitHub.

## AWS training setup update (2026-12-10)

The authorized AWS target is profile `default`, IAM user `usd-capstone`, region
`us-east-1`. Stack `uds-summarizer-training` created a scoped GitHub OIDC role,
SageMaker training role, and immutable ECR training repository; it reuses the
existing SageMaker bucket under `uds-summarizer/`. One `ml.g5.xlarge` on-demand
training instance has quota; the AWS Price List showed $1.408/hour at verification.
GitHub OIDC subjects for this repository include immutable owner/repository IDs;
the exact subject in `infra/aws-training.yaml` is required. Name-only trust was
denied, then the scoped trust was corrected and GitHub assumed the role successfully.
GitHub CI passed and the training image was published to ECR at digest
`sha256:edaccef4e3b2c9402187636fa5fcf4a2f0ec3f2d37bf87136879a22ca08b0380`
(approximately 6.56 GB, built from commit `cff121e`). ECR image storage can incur
ongoing charges. The non-secret GitHub image-digest variable is configured.
The training workflow has a four-hour hard runtime limit, not an account spending
cap. Dataset size, secure transfer of existing service tokens to AWS, and actual
GPU training/evaluation remained unresolved when this note was written.

`deployment/aws` is published. GitHub requires manual dispatch workflows on the
default branch, so AWS workflows on this deployment-only branch support explicit
commit-message markers `[aws:publish]`, `[aws:data]`, `[aws:train]`, and
`[aws:evaluate]`; see `deployment.md` for the required variables and costs.
Never trigger `[aws:train]` without the requested dataset/budget/secret decisions.
The repository is public. Do not commit `.env` or put secrets in workflow inputs,
job environment fields, logs, image layers, or handoff notes. The SageMaker job
receives only a secret ARN and retrieves approved tokens at process startup.

## Streamlit local interface (2026-12-10)

`streamlit_app.py` is an end-user UI for the existing FastAPI service; it does not
load a model itself. The optional `ui` extra contains Streamlit and requests.
From the repository root, run `uv sync --locked --extra dev --extra ui`, then
`uv run --locked --extra ui summarizer-serve` and, in a separate terminal,
`uv run --locked --extra ui streamlit run streamlit_app.py --server.address 127.0.0.1`.
Open `http://localhost:8501`. `SUMMARIZER_API_URL` selects the API base URL and
defaults to `http://127.0.0.1:8000`; do not expose this unauthenticated UI or API
publicly without a deployment security design. UI tests use Streamlit's AppTest;
the real UI-to-local-API-to-trained-model path was also exercised successfully with
a synthetic article. The project still requires AWS setup and cloud deployment work.

## Deployment branch update (2026-12-09)

`deployment/aws` was created locally from `main` at `57d8da4`. It adds a proposed
`deployment.md`, `.github/workflows/ci.yml`, a separate SageMaker inference adapter
(`src/summarizer/inference/sagemaker_api.py`), `docker/Dockerfile.sagemaker-inference`,
and a synthetic-model container test. Run `uv run --extra dev pytest -q`. The adapter
exposes `/ping` and `/invocations` on port 8080, loads `/opt/ml/model` by default, and
the entrypoint accepts SageMaker's `serve` argument. `deployment.md` has the Docker
test command. Python HTTP/entrypoint tests and a synthetic-model Docker container
test passed after starting Docker Desktop. The locally built ARM64 SageMaker image
was approximately 6.3 GB; the target AWS architecture and training image remain
untested. CI has not run on GitHub. No AWS resources, publishing, training job,
secret provisioning, or deploy workflow has been created. AWS account, region,
budget, IAM and secrets are still needed for a capped cloud smoke test. The branch
and its changes must be published before remote CI can run.

On 2026-12-10 the user's `.env` was copied from the `main` worktree into this
worktree with owner-only permissions and remains Git-ignored. Logfire OAuth and a
synthetic local FastAPI inference request were verified in the US project
`creat-app-test/uds-dl-project`: a fresh `POST /summarize` span and summary event
arrived, without the synthetic article or captured FastAPI arguments in inspected
attributes. Do not assume remote SageMaker telemetry or W&B delivery is verified.
Never copy, display, or commit token values when updating this context.

## Project and user intent

The project fine-tunes a Hugging Face sequence-to-sequence model on CNN/DailyMail,
evaluates summaries, serves a FastAPI endpoint, and supports optional SageMaker
training. The user wants a working local workflow, experiment tracking, Logfire
observability, reproducibility, and meaningful summary-quality review. They use a
Hugging Face token for Hugging Face access and prefer to configure secrets in `.env`.
They also want enough information in this file to switch coding agents without losing
context. Update this file when significant architecture, commands, or status change;
keep dated observations distinct from verified current state.

## Git and branch snapshot (2026-12-09)

- Repository: `https://github.com/sourangshupal/uds-dl-project.git`.
- Current branch when written: `sourangshupal/analyze-repo-branches-summary`.
- Local `main`, current branch, and `origin/main` pointed to commit `681d4f4`
  (`Build local-first summarization pipeline`); a direct remote branch listing at the
  time showed only `main`. Recheck the remote rather than assuming that remains true.
- `main` was checked out in another worktree at `/Users/sourangshupal/Downloads/uds-dl-project`.
- Most work described below, including this handoff, was **uncommitted or untracked**
  on the current branch when written. It is not present in `main` at `681d4f4` and
  does not automatically travel to another checkout or branch. Do not discard it.
- `data/`, `artifacts/`, `.venv/`, `.env`, and W&B run files are Git-ignored and
  machine-local. A new checkout will not contain the trained model, data, or reports.

## Architecture and source map

- `src/summarizer/__init__.py` loads `.env` from the **current working directory**
  before Hugging Face imports; existing environment variables take precedence.
- `configs/data.yaml`: `abisee/cnn_dailymail`, config `3.0.0`, revision `96df5e6`,
  seed 42, subsets 2,000 train / 100 validation / 100 test (scaled from the initial
  1,000-article smoke run). Ingestion downloads the complete dataset first.
- `src/summarizer/data/{ingest,prepare,validate}.py`: download, validate nonempty
  article/highlights, seeded shuffle, select, and save Hugging Face DatasetDicts.
  This package was missing from the original commit and was added in this worktree.
- `configs/train.yaml`, `src/summarizer/training/train.py`: FLAN-T5-base, revision
  `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`, one epoch, batch size 4, gradient
  accumulation 2, learning rate 5e-5, 512 input / 128 target tokens. Long articles
  use a deterministic per-example random 512-token window (`select_window`) instead
  of always truncating to the first 512 tokens. Saves model/tokenizer and metadata.
- `src/summarizer/inference/{api,predictor,schemas}.py`: FastAPI `GET /health` and
  `POST /summarize`; CUDA, then Apple MPS, then CPU. Long input is split into chunks,
  each summarized independently with `no_repeat_ngram_size=3` and
  `repetition_penalty=1.2`. `strategy="map_reduce"` (default) runs a final reduce
  pass over the joined chunk notes; `strategy="concatenate"` joins chunk summaries
  directly. Single-chunk articles skip the reduce pass. Requests have a
  100,000-character limit and inference rejects more than 256 chunks.
- `src/summarizer/training/metrics.py`: held-out ROUGE, per-article quality flags,
  aggregate repetition/duplicate-sentence/unsupported-number counts, generation time,
  chunks and CUDA peak memory. Supports `--strategy` and `--nli`. Reports contain
  sensitive text.
- `src/summarizer/training/nli.py`: lazy-loaded local NLI scorer
  (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, override with `--nli-model`) that
  classifies each summary sentence against the source article as entailment,
  contradiction, or neutral/unsupported. Opt-in via `--nli` in evaluation/quality CLIs.
- `src/summarizer/training/quality.py` and `configs/quality_cases.jsonl`: four
  synthetic cases (including a multi-chunk case), repeated-trigram, duplicate-sentence,
  and source-number flags, optional NLI scores, plus human-review fields.
  Heuristics and NLI scores are signals, not proof of factuality; the review set is
  not representative.
- `src/summarizer/observability.py`: Logfire is opt-in using `LOGFIRE_TOKEN`, with
  FastAPI request tracing, job spans and selected structured events. Request arguments,
  validation values and headers are deliberately excluded. Third-party logs, errors,
  URL metadata, SDK settings and local files still require privacy review.
- `src/summarizer/training/tracking.py`: W&B is enabled with `WANDB_API_KEY` or
  `WANDB_MODE=offline`, and disabled with `WANDB_MODE=disabled`. Hugging Face Trainer
  reports numeric training metrics; evaluation and quality jobs use separate W&B runs.
  Previous runs are not automatically imported and account upload was not verified.
- `src/summarizer/cloud/submit_job.py` and `training/sagemaker.py`: capped,
  single-instance managed training; submission is a dry run unless `--submit` is set.
  The caller's `.env` tokens are not automatically passed to the remote training job.
- `dvc.yaml`: ingest → prepare → train → evaluation and quality. No remote is configured.
  Stages have persistent outputs, but reruns may still modify them. The prior training
  predates this DVC configuration; do not represent it as a DVC-recorded experiment.
- `docker/`: training and inference Dockerfiles; see `docs/local-development.md` and
  `docs/sagemaker.md`. `.env`, datasets and artifacts are excluded from build context.
- Further details: `docs/architecture.md`, `docs/evaluation.md`,
  `docs/experiments.md`, `docs/observability.md`, and `docs/sagemaker.md`.

## Environment and credentials

Requires Python 3.12 and `uv`. The local environment was created as `.venv` with
Python 3.12.9. `uv.lock` tracks dependencies. From the repository root:

```sh
uv sync --locked --extra dev
source .venv/bin/activate
```

For a new environment, copy `.env.example` to `.env` only if `.env` does not exist;
do not overwrite user secrets. Supported entries include:

```dotenv
HF_TOKEN=your_hugging_face_token
LOGFIRE_TOKEN=your_logfire_write_token
WANDB_API_KEY=your_wandb_api_key
WANDB_PROJECT=uds-summarizer
# WANDB_ENTITY=your_team
# WANDB_MODE=offline
```

These are separate services and require separate credentials. `HF_TOKEN` is for
Hugging Face, not W&B or Logfire. AWS uses an AWS profile or IAM role, not HF_TOKEN.
Do not display the contents of `.env`; do not embed secrets in DVC files, model
metadata, logs, source, shell history, Docker images, or printed SageMaker requests.
The `.env` file is not automatically copied into containers or remote jobs.

## Commands

Run these from the repository root. Large downloads, training, and full evaluation
are time-consuming and write local artifacts; avoid rerunning them unnecessarily.

```sh
# Tests and lock validation
uv run --extra dev pytest -q
uv lock --check

# Dataset, training, and the full held-out evaluation
uv run summarizer-ingest
uv run summarizer-prepare
uv run summarizer-train
uv run summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json

# Faster one-example metrics smoke test and curated quality review
uv run summarizer-evaluate --model artifacts/models/latest --limit 1 --output artifacts/evaluations/finetuned-smoke.json
uv run summarizer-quality

# Run inference
uv run summarizer-serve
curl http://localhost:8000/health
curl -X POST http://localhost:8000/summarize -H 'Content-Type: application/json' -d '{"text":"A news article goes here."}'

# Inspect DVC without training; reproduction can trigger the whole pipeline
uv run dvc dag
uv run dvc repro --dry
uv run dvc repro
uv run dvc exp run
```

For SageMaker's required image, role, S3 data/output/checkpoint arguments and dry-run
example, see `docs/sagemaker.md`; `--submit` creates a billable external job.
For Docker build/run commands, see `docs/local-development.md`.

## Local results and verification (2026-12-09)

These are historical measurements for this particular machine and model, not a
guarantee about the current checkout or future runs:

- The full raw dataset and prepared 1,000/100/100 subsets were downloaded locally.
  Full raw data was approximately 1.3 GB. Full training used Apple MPS: 125 optimizer
  steps, 812.1 s, mean training loss 1.9896, validation loss 1.6424. The model was
  saved to `artifacts/models/latest`, with checkpoints 100 and 125.
- Full test evaluation: 100 examples, none skipped, ROUGE-1 0.344615, ROUGE-2
  0.148999, ROUGE-L 0.228830, ROUGE-Lsum 0.287906; total 658.17 s, mean generation
  6.575 s per article, median 5.415 s, 221 total chunks. Results are in
  `artifacts/evaluations/finetuned.json` if local artifacts remain available. Base
  model evaluation covered only one example and is not a sound comparison.
- A real default API request using the fine-tuned model returned HTTP 200. The base
  model produced an unsupported location in a different example. ROUGE cannot verify
  factuality.
- The curated review produced `artifacts/evaluations/quality-review.json`; the
  separately annotated `quality-human-reviewed.json` documented that the model
  assigned a candidate 57 votes instead of 63 and omitted uncertainty in a medical
  case. The numeric heuristic missed the incorrect assignment. These ignored files
  are local, not Git-persisted.
- Eleven tests passed after the integration changes. DVC DAG and dry-run validation,
  an offline one-step W&B Trainer run, offline real-model W&B evaluation, and an
  in-memory Logfire FastAPI span/privacy check succeeded. Live W&B and Logfire export
  were not verified because no service tokens were provided in the session.
- Docker CLI was installed but its daemon was unavailable, so image build/run was
  not verified. No SageMaker job or endpoint was submitted or deployed.

## Open work and cautions

- Once the user configures credentials, verify live Logfire and W&B delivery without
  reading or exposing secret values. Avoid publishing or transmitting data beyond the
  user-authorized service and scope. Review W&B and Logfire metadata settings.
- Git-track the DVC configuration and source before relying on Git-based DVC
  experiments. Configure a suitable DVC remote and permissions if shared artifact
  persistence is desired. The first real reproduction creates `dvc.lock` and may
  download and retrain; the earlier dry run did not create a recorded pipeline run.
- Improve factuality and repetition evaluation with a larger, reviewed and
  representative set. The current three cases and simple flags are a smoke test.
- `docs/observability.md` documents known telemetry privacy boundaries. The app's
  `.env` lookup depends on the working directory; verify this when using other
  launchers, containers or cloud jobs.
- Actual source and reports take precedence if this handoff becomes stale. Avoid
  assuming availability of ignored local artifacts or relying on historical metrics
  as a fresh benchmark.
