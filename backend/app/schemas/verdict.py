from typing import List, Literal
from pydantic import BaseModel, Field

class CriterionScore(BaseModel):
    name: str = Field(..., description="The name of the criterion being evaluated")
    score_a: float = Field(..., ge=0.0, le=10.0, description="Score for candidate A (0-10)")
    score_b: float = Field(..., ge=0.0, le=10.0, description="Score for candidate B (0-10)")
    reason: str = Field(..., description="Brief reason for this criterion's score")

class StructuredVerdict(BaseModel):
    criteria: List[CriterionScore] = Field(..., description="List of criterion evaluations")
    overall_score_a: float = Field(..., ge=0.0, le=10.0, description="Overall score for candidate A (0-10)")
    overall_score_b: float = Field(..., ge=0.0, le=10.0, description="Overall score for candidate B (0-10)")
    winner: Literal["A", "B", "TIE"] = Field(..., description="The designated winner: A, B, or TIE")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0.0 to 1.0)")
    rationale: str = Field(..., description="Overall evaluation rationale explaining the verdict")
