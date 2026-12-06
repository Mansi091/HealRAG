import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import structlog

from config import settings
from core.graph.workflow import run_healrag_pipeline
from core.caching.redis_cache import redis_cache
from core.ingestion.indexer import index_documents
from core.evaluation.ragas_evaluator import ragas_evaluator
from core.evaluation.baseline import baseline_manager
from core.evaluation.regression import regression_detector
from core.health.health_checker import health_checker
from core.healing.recovery import system_recovery
from core.evidence.evidence_logger import evidence_logger

logger = structlog.get_logger(__name__)

MAX_UPLOAD_FILES = 10
MAX_UPLOAD_SIZE = 20 * 1024 * 1024
ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}

app = FastAPI(
    title="HealRAG API",
    description="Self-Healing Retrieval-Augmented Generation API with LangGraph and RAGAS",
    version="1.0.0"
)

# Enable CORS for React frontend & dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request & Response Schemas
class QueryRequest(BaseModel):
    question: str = Field(..., example="What key failure modes affect standard RAG systems?")


class BaselineRequest(BaseModel):
    force_overwrite: bool = Field(default=False)


@app.get("/")
def read_root():
    return {
        "system": "HealRAG",
        "description": "Self-Healing RAG Architecture",
        "status": "online",
        "docs": "/docs"
    }


@app.get("/health")
def get_health():
    """GET /health - Returns current multi-component system health status."""
    report = health_checker.check_health()
    return report.dict()


@app.post("/query")
def process_query(request: QueryRequest):
    """POST /query - Executes HealRAG pipeline with self-healing retries."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        # Check semantic cache first
        cached = redis_cache.get_cached_response(request.question)
        if cached:
            return cached

        # Run pipeline if not cached
        response = run_healrag_pipeline(request.question)
        
        # Save to cache
        redis_cache.set_cached_response(request.question, response)
        
        return response
    except Exception as e:
        logger.error("error_processing_query", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def trigger_ingestion():
    """POST /ingest - Triggers document loading, splitting, embedding, and indexing."""
    try:
        result = index_documents()
        return result
    except Exception as e:
        logger.error(f"Error during ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents/upload")
def upload_documents(files: List[UploadFile] = File(...)):
    """Stores supported documents and indexes them for immediate use."""
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one document to upload.")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Upload at most {MAX_UPLOAD_FILES} files at a time.",
        )

    documents_dir = Path(settings.DOCS_DIR)
    validated_files = []
    seen_names = set()

    for uploaded_file in files:
        original_name = uploaded_file.filename or ""
        filename = os.path.basename(original_name.replace("\\", "/"))
        extension = Path(filename).suffix.lower()

        if not filename or filename in {".", ".."}:
            raise HTTPException(status_code=400, detail="Each upload must have a filename.")
        if extension not in ALLOWED_DOCUMENT_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type for '{filename}'. Upload PDF, TXT, or MD files.",
            )
        if filename in seen_names:
            raise HTTPException(status_code=400, detail=f"'{filename}' was selected more than once.")
        if (documents_dir / filename).exists():
            raise HTTPException(
                status_code=409,
                detail=f"'{filename}' already exists in the document library.",
            )

        seen_names.add(filename)
        validated_files.append((uploaded_file, filename))

    staged_files = []
    stored_files = []
    try:
        documents_dir.mkdir(parents=True, exist_ok=True)

        for uploaded_file, filename in validated_files:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".healrag-upload-",
                suffix=".tmp",
                dir=documents_dir,
            )
            temporary_path = Path(temporary_name)
            staged_files.append((temporary_path, documents_dir / filename, filename))

            total_size = 0
            with os.fdopen(descriptor, "wb") as temporary_file:
                while True:
                    chunk = uploaded_file.file.read(64 * 1024)
                    if not chunk:
                        break
                    total_size += len(chunk)
                    if total_size > MAX_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail=f"'{filename}' exceeds the 20 MB per-file upload limit.",
                        )
                    temporary_file.write(chunk)

            if total_size == 0:
                raise HTTPException(status_code=400, detail=f"'{filename}' is empty.")

        for _, destination, filename in staged_files:
            if destination.exists():
                raise HTTPException(
                    status_code=409,
                    detail=f"'{filename}' already exists in the document library.",
                )

        for temporary_path, destination, _ in staged_files:
            os.replace(temporary_path, destination)
            stored_files.append(destination)
    except HTTPException:
        for temporary_path, _, _ in staged_files:
            temporary_path.unlink(missing_ok=True)
        for destination in stored_files:
            destination.unlink(missing_ok=True)
        raise
    except OSError as exc:
        for temporary_path, _, _ in staged_files:
            temporary_path.unlink(missing_ok=True)
        for destination in stored_files:
            destination.unlink(missing_ok=True)
        logger.exception("document_upload_storage_failed", error=str(exc))
        raise HTTPException(status_code=500, detail="Could not store uploaded documents.") from exc

    filenames = [filename for _, filename in validated_files]
    try:
        result = index_documents(docs_dir=str(documents_dir))
    except Exception as exc:
        logger.exception("document_upload_indexing_failed", error=str(exc))
        raise HTTPException(
            status_code=500,
            detail="Documents were uploaded, but indexing failed. Retry indexing from the document library.",
        ) from exc

    return {**result, "uploaded_files": filenames}


@app.post("/evaluate")
def trigger_evaluation():
    """POST /evaluate - Runs RAGAS evaluation against golden dataset."""
    try:
        metrics = ragas_evaluator.evaluate(run_healrag_pipeline)
        report = regression_detector.detect_regression(metrics)
        return {
            "metrics": metrics,
            "regression_report": report.dict()
        }
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/evaluation")
def get_evaluation():
    """GET /evaluation - Returns latest baseline metrics and regression state."""
    baseline = baseline_manager.get_baseline()
    if not baseline:
        return {
            "baseline": None,
            "status": "No baseline established. Run POST /evaluate first."
        }
    report = regression_detector.detect_regression(baseline)
    return {
        "baseline": baseline,
        "regression_report": report.dict()
    }


@app.post("/baseline")
def set_baseline(request: BaselineRequest):
    """POST /baseline - Explicitly saves or updates baseline evaluation metrics."""
    metrics = ragas_evaluator.evaluate(run_healrag_pipeline)
    res = baseline_manager.create_or_update_baseline(metrics, force_overwrite=request.force_overwrite)
    return res


@app.get("/evidence")
def get_evidence(limit: int = 50):
    """GET /evidence - Returns recent healing journal events."""
    events = evidence_logger.get_recent_events(limit=limit)
    return {
        "total_events": len(events),
        "events": events
    }


@app.post("/recover")
def trigger_recovery():
    """POST /recover - Triggers automated recovery workflow when health is DEGRADED."""
    health = health_checker.check_health()
    action = system_recovery.diagnose_issue(health.dict())
    result = system_recovery.execute_recovery(action)

    # Re-evaluate to verify recovery
    new_metrics = ragas_evaluator.evaluate(run_healrag_pipeline)
    new_health = health_checker.check_health()

    return {
        "recovery_result": result.dict(),
        "post_recovery_metrics": new_metrics,
        "post_recovery_health": new_health.dict(),
        "verified": new_health.status == "HEALTHY"
    }
