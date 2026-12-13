from pydantic import BaseModel, Field

class SummarizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100000)

class SummarizeResponse(BaseModel):
    summary: str
    input_tokens: int
    chunk_count: int
    generation_seconds: float
    strategy: str = "concatenate"
