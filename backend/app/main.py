import uuid
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from app.core.config import settings
from app.db.database import engine, Base
import app.db.models

from app.schemas.test_case import TestSuite
from app.services.provider import get_judge_provider

# Initialize database tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="FastAPI Application Layer for JudgeBench evaluation service"
)

# CORS configuration for the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def sanitize_error(err: Dict[str, Any]) -> Dict[str, Any]:
    clean = {}
    for k, v in err.items():
        if k == "ctx" and isinstance(v, dict):
            clean[k] = {ctx_k: str(ctx_v) for ctx_k, ctx_v in v.items()}
        else:
            try:
                json.dumps(v)
                clean[k] = v
            except TypeError:
                clean[k] = str(v)
    return clean

# Unified structured error responses
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "detail": [sanitize_error(e) for e in exc.errors()]
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "HTTP Error",
            "detail": exc.detail
        }
    )

# In-memory storage for non-blocking background executions
EVALUATIONS_DB: Dict[str, Dict[str, Any]] = {}
BIAS_DB: Dict[str, Dict[str, Any]] = {}
VALIDATION_DB: Dict[str, Dict[str, Any]] = {}

class BiasRunRequest(BaseModel):
    bias_type: str = Field(..., description="Type of bias experiment to run: position, verbosity, self_enhancement, style, or score_clustering")
    suite: TestSuite
    generator_model: Optional[str] = "gpt-4o"
    generator_provider: Optional[str] = "openai"
    output_dir: Optional[str] = None

class ValidationRunRequest(BaseModel):
    suite: TestSuite
    gold_labels: Dict[str, str] = Field(..., description="Map of case_id to gold_winner ('A', 'B', or 'TIE')")
    adversarial_suites: List[TestSuite] = Field(default_factory=list)
    runs: Optional[int] = 3
    output_path: Optional[str] = None

# Background Task Runners
async def run_evaluation_task(evaluation_id: str, suite_data: dict, reverse_order: bool):
    try:
        suite = TestSuite(**suite_data)
        from app.services.evaluator import EvaluationEngine
        engine = EvaluationEngine()
        report = await engine.evaluate_suite(suite, reverse_order=reverse_order)
        
        EVALUATIONS_DB[evaluation_id].update({
            "status": "completed",
            "report": report,
            "completed_at": datetime.now(timezone.utc).isoformat()
        })
    except Exception as e:
        EVALUATIONS_DB[evaluation_id].update({
            "status": "failed",
            "error": str(e),
            "completed_at": datetime.now(timezone.utc).isoformat()
        })

async def run_bias_task(task_id: str, request_data: dict):
    try:
        bias_type = request_data["bias_type"]
        suite = TestSuite(**request_data["suite"])
        output_dir = request_data.get("output_dir")
        
        if bias_type == "position":
            from app.services.position_bias import PositionBiasExperiment
            experiment = PositionBiasExperiment(provider=get_judge_provider())
            results = await experiment.run_experiment(suite, output_dir=output_dir or "experiments/position_bias")
        elif bias_type == "verbosity":
            from app.services.verbosity_bias import VerbosityBiasExperiment
            experiment = VerbosityBiasExperiment(provider=get_judge_provider())
            results = await experiment.run_experiment(suite, output_dir=output_dir or "experiments/verbosity_bias")
        elif bias_type == "self_enhancement":
            from app.services.self_enhancement import SelfEnhancementExperiment
            experiment = SelfEnhancementExperiment(provider=get_judge_provider())
            gen_metadata = {
                "generator_model": request_data.get("generator_model", "gpt-4o"),
                "generator_provider": request_data.get("generator_provider", "openai")
            }
            results = await experiment.run_analysis(suite, generator_metadata=gen_metadata, output_dir=output_dir or "experiments/self_enhancement")
        elif bias_type == "style":
            from app.services.style_bias import StyleBiasExperiment
            experiment = StyleBiasExperiment(provider=get_judge_provider())
            results = await experiment.run_experiment(suite, output_dir=output_dir or "experiments/style_bias")
        elif bias_type == "score_clustering":
            from app.services.score_clustering import ScoreClusteringExperiment
            experiment = ScoreClusteringExperiment(provider=get_judge_provider())
            results = await experiment.run_experiment(suite, output_dir=output_dir or "experiments/score_clustering")
        else:
            raise ValueError(f"Invalid bias_type: {bias_type}")

        BIAS_DB[task_id].update({
            "status": "completed",
            "results": results,
            "completed_at": datetime.now(timezone.utc).isoformat()
        })
    except Exception as e:
        BIAS_DB[task_id].update({
            "status": "failed",
            "error": str(e),
            "completed_at": datetime.now(timezone.utc).isoformat()
        })

async def run_validation_task(task_id: str, request_data: dict):
    try:
        suite = TestSuite(**request_data["suite"])
        adv_suites = [TestSuite(**a) for a in request_data["adversarial_suites"]]
        gold_labels = request_data["gold_labels"]
        runs = request_data.get("runs", 3)
        output_path = request_data.get("output_path") or "reports/validation_results.json"
        
        # Save gold labels to temporary path to allow load
        temp_gold = Path("data/temp_gold_labels.json")
        temp_gold.parent.mkdir(parents=True, exist_ok=True)
        temp_gold.write_text(json.dumps(gold_labels), encoding="utf-8")

        try:
            from app.services.validation import JudgeValidationService
            service = JudgeValidationService(provider=get_judge_provider())
            results = await service.run_validation(
                suite=suite,
                gold_labels_path=str(temp_gold),
                adversarial_suites=adv_suites,
                runs=runs,
                output_path=output_path
            )
        finally:
            if temp_gold.exists():
                temp_gold.unlink()

        VALIDATION_DB[task_id].update({
            "status": "completed",
            "results": results,
            "completed_at": datetime.now(timezone.utc).isoformat()
        })
    except Exception as e:
        VALIDATION_DB[task_id].update({
            "status": "failed",
            "error": str(e),
            "completed_at": datetime.now(timezone.utc).isoformat()
        })

# ----------------- FastAPI Routes -----------------

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "judgebench"}

@app.post("/api/suites/validate")
async def validate_suite(suite: TestSuite):
    ids = [c.id for c in suite.cases]
    if len(ids) != len(set(ids)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Duplicate case IDs found in suite"
        )
    return {
        "status": "PASS",
        "suite_name": suite.suite_name,
        "cases_count": len(suite.cases),
        "rubric_criteria_count": len(suite.rubric)
    }

@app.post("/api/evaluations/run", status_code=status.HTTP_202_ACCEPTED)
async def run_evaluation(suite: TestSuite, background_tasks: BackgroundTasks, reverse_order: bool = False):
    evaluation_id = str(uuid.uuid4())
    EVALUATIONS_DB[evaluation_id] = {
        "id": evaluation_id,
        "status": "running",
        "suite_name": suite.suite_name,
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    background_tasks.add_task(run_evaluation_task, evaluation_id, suite.model_dump(), reverse_order)
    return {"id": evaluation_id, "status": "running"}

@app.get("/api/evaluations")
async def list_evaluations():
    return list(EVALUATIONS_DB.values())

@app.get("/api/evaluations/{id}")
async def get_evaluation(id: str):
    if id not in EVALUATIONS_DB:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation not found")
    return EVALUATIONS_DB[id]

@app.post("/api/bias/run", status_code=status.HTTP_202_ACCEPTED)
async def run_bias(request: BiasRunRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    BIAS_DB[task_id] = {
        "id": task_id,
        "status": "running",
        "bias_type": request.bias_type,
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    background_tasks.add_task(run_bias_task, task_id, request.model_dump())
    return {"id": task_id, "status": "running"}

@app.get("/api/bias/results")
async def list_bias_results():
    return list(BIAS_DB.values())

@app.post("/api/validation/run", status_code=status.HTTP_202_ACCEPTED)
async def run_validation(request: ValidationRunRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    VALIDATION_DB[task_id] = {
        "id": task_id,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    background_tasks.add_task(run_validation_task, task_id, request.model_dump())
    return {"id": task_id, "status": "running"}

@app.get("/api/reports/{id}")
async def get_report(id: str):
    paths_to_check = [
        Path(f"reports/{id}.json"),
        Path(f"reports/{id}/consolidated_report.json"),
        Path(f"backend/reports/{id}.json"),
        Path(f"backend/reports/{id}/consolidated_report.json")
    ]
    for p in paths_to_check:
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
                
    if id in EVALUATIONS_DB and "report" in EVALUATIONS_DB[id]:
        return EVALUATIONS_DB[id]["report"]
        
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")
