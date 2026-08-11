from typing import Optional, List
import math
from pydantic import BaseModel, Field, field_validator, model_validator

class RubricCriterion(BaseModel):
    name: str
    definition: str
    weight: float = 1.0
    min_score: float = 0.0
    max_score: float = 10.0

    @field_validator('weight')
    @classmethod
    def validate_weight(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Weight cannot be negative.")
        return v

class TestCase(BaseModel):
    id: str
    input: str
    system_prompt: str
    model_output: str
    expected_output: Optional[str] = None
    criteria: List[RubricCriterion] = Field(default_factory=list)

class TestSuite(BaseModel):
    suite_name: str
    version: str = "1.0"
    rubric: List[RubricCriterion] = Field(default_factory=list)
    cases: List[TestCase] = Field(default_factory=list)

    @model_validator(mode='after')
    def validate_suite(self) -> 'TestSuite':
        # 1. Reject empty suite cases
        if not self.cases:
            raise ValueError("Suite cases list cannot be empty.")
        
        # 2. Reject duplicate case IDs
        case_ids = [c.id for c in self.cases]
        if len(case_ids) != len(set(case_ids)):
            duplicates = {x for x in case_ids if case_ids.count(x) > 1}
            raise ValueError(f"Duplicate case IDs found: {', '.join(duplicates)}")
            
        # 3. Reject negative weights (already handled by RubricCriterion validator, but safe to verify here too)
        for criterion in self.rubric:
            if criterion.weight < 0:
                raise ValueError(f"Rubric criterion '{criterion.name}' has a negative weight: {criterion.weight}")
                
        # 4. Reject rubric weights not summing to 1.0
        if not self.rubric:
            raise ValueError("Suite rubric cannot be empty and must have weights summing to 1.0.")
            
        total_weight = sum(c.weight for c in self.rubric)
        if not math.isclose(total_weight, 1.0, rel_tol=1e-9):
            raise ValueError(f"Rubric weights must sum to 1.0. Got {total_weight}")
            
        return self
