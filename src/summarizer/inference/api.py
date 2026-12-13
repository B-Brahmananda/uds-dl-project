import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from summarizer.config import load_config
from summarizer.inference.predictor import InvalidInput, Summarizer
from summarizer.inference.schemas import SummarizeRequest, SummarizeResponse
from summarizer.observability import flush_observability, instrument_api
import logfire

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config(os.environ.get("INFERENCE_CONFIG", "configs/inference.yaml"))
    app.state.predictor = Summarizer(os.environ.get("MODEL_PATH", cfg["model_path"]), cfg["max_input_tokens"], cfg["max_new_tokens"], cfg["num_beams"], strategy=cfg.get("strategy", "map_reduce"))
    logfire.info("Inference model loaded")
    try:
        yield
    finally:
        del app.state.predictor
        logfire.info("Inference service stopped")
        flush_observability()

app = FastAPI(title="News Summarizer", lifespan=lifespan)
instrument_api(app)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest):
    try:
        result = app.state.predictor.summarize(request.text)
        logfire.info("Summary generated", input_tokens=result["input_tokens"], chunk_count=result["chunk_count"], generation_seconds=result["generation_seconds"])
        return result
    except InvalidInput as exc:
        logfire.warning("Summary input rejected")
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def main():
    import uvicorn
    uvicorn.run("summarizer.inference.api:app", host="0.0.0.0", port=8000)
