from sqlalchemy import Column, Integer, String, Float, DateTime, Text
from sqlalchemy.sql import func
from app.db.database import Base

class Evaluation(Base):
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, index=True)
    evaluation_id = Column(String, index=True, nullable=False)
    test_case_id = Column(String, index=True, nullable=False)
    model_a = Column(String, nullable=False)
    model_b = Column(String, nullable=True)
    judge_model = Column(String, nullable=False)
    winner = Column(String, nullable=False)
    score_a = Column(Float, nullable=True)
    score_b = Column(Float, nullable=True)
    latency_ms = Column(Float, nullable=False)
    judge_input_tokens = Column(Integer, nullable=False)
    judge_output_tokens = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class UsageRecord(Base):
    __tablename__ = "usage_records"

    id = Column(Integer, primary_key=True, index=True)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    input_tokens = Column(Integer, nullable=False)
    output_tokens = Column(Integer, nullable=False)
    total_tokens = Column(Integer, nullable=False)
    latency_ms = Column(Float, nullable=False)
    estimated_cost = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
