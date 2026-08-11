from pydantic import BaseModel
from datetime import datetime
from typing import Optional

class EvaluationRecord(BaseModel):
    evaluation_id: str
    test_case_id: str
    model_a: str
    model_b: Optional[str] = None
    judge_model: str
    winner: str
    score_a: Optional[float] = None
    score_b: Optional[float] = None
    latency_ms: float
    judge_input_tokens: int
    judge_output_tokens: int
    created_at: datetime
