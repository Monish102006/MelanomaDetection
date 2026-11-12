"""FastAPI transport layer for the melanoma analysis workflow."""

import io
import json
import logging
import math
import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np
from pymongo.errors import PyMongoError
from pymongo import UpdateOne


import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request, Depends
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from dotenv import load_dotenv
PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env", override=False)

from bson import ObjectId
from .auth import router as auth_router, get_current_user, PRIVILEGED_ROLES
from .admin import router as admin_router
from .schemas import (
    AnalysisResponse, AnalysisListItem, PatientSummary, PhaseStatus,
    DiagnosisResultOut, DiagnosisInfoOut, FeatureScoreOut,
    SegmentationInfoOut, ExplainabilityInfoOut, PreprocessingInfoOut,
    PipelineInfoOut, MetadataInfoOut, MedicalEvidenceOut,
    ExplanationOut, ReportOut, PreprocessResponse, ScaleCalibrationOut,
    EvolutionOut, EvolutionChangesOut, EvolutionComparisonOut,
    UploadedImageOut,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
REPORTS_DIR = OUTPUTS_DIR / "reports"
UPLOADS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def _user_id_filter(user_id: str):
    """Ensure user_id matches either string or ObjectId representation for strict practitioner data isolation."""
    user_str = str(user_id).strip()
    if ObjectId.is_valid(user_str):
        return {"$in": [user_str, ObjectId(user_str)]}
    return user_str

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpeg", ".jpg", ".png", ".webp"}

app = FastAPI(
    title="Melanoma Supervisor API",
    version="2.0.0",
    description="AI-assisted CaseState-driven melanoma analysis workflow",
)

@app.on_event("startup")
async def startup_event():
    import asyncio
    from . import db as _db_mod

    async def _db_setup():
        from .auth import seed_admin
        await seed_admin()

        # Per-user data isolation setup
        _startup_db = _db_mod.get_db()
        if _startup_db is not None:
            await _startup_db["uploads"].create_index(
                [("user_id", 1), ("upload_id", 1)], unique=True, name="owned_upload",
            )
            await _startup_db["uploads"].create_index(
                [("user_id", 1), ("analysis_id", 1)], name="assessment_uploads",
            )
            # Create compound index for efficient per-user history queries
            try:
                await _startup_db["analyses"].create_index(
                    [("user_id", 1), ("diagnosis.metadata.timestamp", -1)],
                    name="user_id_timestamp",
                    background=True,
                )
            except Exception as _idx_err:
                logger.warning(f"Could not create analyses index: {_idx_err}")
            # Tag all pre-existing legacy records (no user_id) with a sentinel
            # value so they are NEVER returned to any authenticated user.
            try:
                _legacy = await _startup_db["analyses"].update_many(
                    {"user_id": {"$exists": False}},
                    {"$set": {"user_id": "__legacy__"}},
                )
                if _legacy.modified_count:
                    logger.info(
                        f"Tagged {_legacy.modified_count} legacy analysis record(s) "
                        "with user_id='__legacy__' to prevent cross-user data leakage."
                    )
            except Exception as _leg_err:
                logger.warning(f"Could not tag legacy analyses: {_leg_err}")

    # ── Warm-up: pre-load AI models at startup to eliminate first-request delay ──
    def _warm_up_models():
        if _models_available():
            try:
                supervisor = _get_supervisor()
                supervisor.vision._engine_instance()
                logger.info("startup_event: Vision models loaded and ready.")
                supervisor.evidence.warm_up()
                logger.info("startup_event: Evidence models loaded and ready.")
            except Exception as _wu_err:
                logger.warning(f"startup_event: model warm-up failed (non-fatal): {_wu_err}")
        else:
            logger.info("startup_event: model checkpoints not found — skipping warm-up.")

    # Run model loading on a daemon thread so WatchFiles reload and shutdown never hang,
    # while exposing an awaitable asyncio.Future at app.state.model_warmup.
    loop = asyncio.get_running_loop()
    warmup_future = loop.create_future()
    app.state.model_warmup = warmup_future

    def _run_warmup_thread():
        try:
            _warm_up_models()
        finally:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(
                        lambda: warmup_future.set_result(None) if not warmup_future.done() else None
                    )
            except RuntimeError:
                pass

    threading.Thread(
        target=_run_warmup_thread,
        name="model-warmup",
        daemon=True,
    ).start()

    # Probe MongoDB once before running index creation or seeding.
    db_connected = False
    try:
        if get_db is _db_mod.get_db or get_db() is not None:
            db_connected = await ping_db(timeout_seconds=12.0, force=True)
    except Exception as _ping_err:
        logger.warning(f"startup_event: MongoDB connectivity probe failed: {_ping_err}")

    if db_connected:
        try:
            await asyncio.wait_for(_db_setup(), timeout=10.0)
        except asyncio.TimeoutError:
            mark_db_unavailable(TimeoutError("MongoDB startup setup timed out after 10 s"))
            logger.warning(
                "startup_event: MongoDB setup timed out after 10 s "
                "(DNS or network unreachable). The API will start without DB; "
                "DB-backed features will be unavailable until connectivity is restored."
            )
        except PyMongoError as _mongo_err:
            mark_db_unavailable(_mongo_err)
            logger.warning(f"startup_event: MongoDB unreachable during setup: {_mongo_err}")
        except Exception as _startup_err:
            logger.warning(f"startup_event: non-fatal error during DB setup: {_startup_err}")
    else:
        logger.warning(
            "startup_event: MongoDB is unreachable or unconfigured — starting without DB; "
            "analyses use in-memory fallback and DB-only auth/admin routes return 503 until connectivity returns."
        )


@app.on_event("shutdown")
async def shutdown_event():
    close_db()
cors_origins = [origin.strip() for origin in os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173",
).split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(auth_router)
app.include_router(admin_router)
app.mount("/static/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/static/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

analyses_store: Dict[str, AnalysisResponse] = {}
_supervisor_instance = None
_supervisor_init_lock = threading.Lock()
from .db import get_db, ping_db, mark_db_unavailable, close_db, get_db_diagnostics


def _config() -> dict:
    try:
        with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as config_file:
            return yaml.safe_load(config_file) or {}
    except Exception:
        logger.exception("Configuration could not be loaded")
        return {}


def _resolve_project_path(value: Optional[str], default: Path) -> Path:
    """Resolve a configured path relative to the repository root."""
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _configured_model_paths() -> tuple[Path, Path]:
    """Return the checkpoints actually used by the diagnosis engine."""
    config = _config()
    paths = config.get("paths", {})
    checkpoints_dir = _resolve_project_path(
        paths.get("checkpoints"), PROJECT_ROOT / "checkpoints"
    )
    classification_path = _resolve_project_path(
        paths.get("classification_checkpoint"),
        PROJECT_ROOT / "checkpoints" / "best_swin_checkpoint.pth",
    )
    segmentation_path = _resolve_project_path(
        config.get("segmentation", {}).get("checkpoint"),
        checkpoints_dir / "best_segformer_melanoma.pth",
    )
    return classification_path, segmentation_path


def _models_available() -> bool:
    """Check the configured classification and segmentation checkpoints."""
    return all(path.is_file() for path in _configured_model_paths())


def _get_supervisor():
    global _supervisor_instance
    if _supervisor_instance is None:
        with _supervisor_init_lock:
            if _supervisor_instance is None:
                from src.agents.orchestrator import OrchestratorAgent
                _supervisor_instance = OrchestratorAgent(str(PROJECT_ROOT / "config.yaml"))
                logger.info("Supervisor Agent initialized")
    return _supervisor_instance


def _output_url(path: Optional[str], folder: str) -> Optional[str]:
    if not path:
        return None
    return f"/static/outputs/{folder}/{Path(path).name}"


def _ensure_pdf_report(analysis_data: Any) -> Optional[str]:
    """Ensure a PDF exists on disk and return its URL path (/static/outputs/reports/...).
    If report.pdf_url is already valid and the file exists on disk, return it.
    If not, check if a matching PDF exists in outputs/reports/.
    If still not, generate the PDF on-demand from the analysis record.
    """
    try:
        if isinstance(analysis_data, dict):
            analysis_id = analysis_data.get("analysis_id")
            report_dict = analysis_data.get("report") or {}
            current_pdf_url = report_dict.get("pdf_url")
            diag_dict = analysis_data.get("diagnosis")
            expl_dict = analysis_data.get("explanation")
            evidence_data = analysis_data.get("evidence") or []
        else:
            analysis_id = getattr(analysis_data, "analysis_id", None)
            report_obj = getattr(analysis_data, "report", None)
            current_pdf_url = getattr(report_obj, "pdf_url", None) if report_obj else None
            diag_dict = getattr(analysis_data, "diagnosis", None)
            expl_dict = getattr(analysis_data, "explanation", None)
            evidence_data = getattr(analysis_data, "evidence", []) or []

        if not analysis_id:
            return None

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        # 1. If current_pdf_url is set, verify file exists on disk
        if current_pdf_url:
            clean_rel = current_pdf_url.replace("/static/", "").replace("/", os.sep)
            if (PROJECT_ROOT / clean_rel).is_file():
                return current_pdf_url

        # 2. Check outputs/reports for an existing file matching this analysis_id
        matches = sorted(list(REPORTS_DIR.glob(f"{analysis_id}*.pdf")), key=os.path.getmtime, reverse=True)
        if matches and matches[0].is_file():
            return f"/static/outputs/reports/{matches[0].name}"

        status = analysis_data.get("status") if isinstance(analysis_data, dict) else getattr(analysis_data, "status", None)
        if status in ("running", "pending", "failed", "error", "image_quality_insufficient", "segmentation_failed"):
            return None

        # 3. Generate on-demand if we have diagnosis data
        if not diag_dict:
            return None

        from src.engine.diagnosis import DiagnosisResult
        from src.agents.explainability import ExplanationResult
        from src.agents.report_generator import ReportRenderer

        if hasattr(diag_dict, "model_dump"):
            diag_data = diag_dict.model_dump(mode="json")
        elif isinstance(diag_dict, dict):
            diag_data = dict(diag_dict)
        else:
            diag_data = vars(diag_dict)

        if "metadata" not in diag_data or not isinstance(diag_data["metadata"], dict):
            diag_data["metadata"] = {}
        candidate_upload = UPLOADS_DIR / f"{analysis_id}.png"
        if candidate_upload.is_file():
            diag_data["metadata"]["image_path"] = str(candidate_upload)
        elif not diag_data["metadata"].get("image_path"):
            diag_data["metadata"]["image_path"] = ""

        if "timestamp" not in diag_data["metadata"]:
            diag_data["metadata"]["timestamp"] = datetime.now()

        diag_core = diag_data.get("diagnosis") or {}
        if not isinstance(diag_core, dict) or diag_core.get("confidence") is None or "probabilities" not in diag_data:
            return None

        diag = DiagnosisResult.model_validate(diag_data)

        if hasattr(expl_dict, "model_dump"):
            expl_data = expl_dict.model_dump(mode="json")
        elif isinstance(expl_dict, dict):
            expl_data = dict(expl_dict)
        else:
            expl_data = vars(expl_dict) if expl_dict else {}

        expl = ExplanationResult(
            summary=expl_data.get("summary") or "Skin lesion diagnostic evaluation.",
            reasoning=expl_data.get("reasoning") or [],
            evidence_citations=expl_data.get("evidence_citations") or [],
            confidence_assessment=expl_data.get("confidence_assessment") or "moderate",
            next_steps=expl_data.get("next_steps"),
            limitations=expl_data.get("limitations") or [],
            grad_cam_reliable=bool(expl_data.get("grad_cam_reliable", False)),
            flags=expl_data.get("flags") or [],
        )

        renderer = ReportRenderer({"output_dir": str(REPORTS_DIR)})
        pdf_path = renderer._generate_pdf(diag, evidence_data, expl, analysis_id)
        if pdf_path and Path(pdf_path).is_file():
            return f"/static/outputs/reports/{Path(pdf_path).name}"
    except Exception as e:
        logger.warning(f"Could not generate/ensure PDF report for {analysis_id}: {e}")
    return None


def _workflow_to_response(state, original_image_url: Optional[str]) -> AnalysisResponse:
    phase_names = {
        "diagnosis": (1, "Diagnosis"),
        "medical_evidence": (2, "Medical Evidence"),
        "explanation": (3, "Explanation"),
        "report": (4, "Report Generation"),
    }
    # CaseState records decisions/actions instead of fixed phases. Preserve a
    # compact legacy projection for the existing UI clients.
    phases = []
    if hasattr(state, "phases"):
        for key, (number, name) in phase_names.items():
            phase = state.phases[key]
            phases.append(PhaseStatus(phase=number, name=name, status=phase.status,
                started_at=phase.started_at, completed_at=phase.completed_at, error=phase.error))
    else:
        actions = {event.action: event for event in state.tool_executions}
        for number, (action, name) in enumerate((("analyze_image", "Vision"), ("request_clinical_context", "Clinical Context"), ("retrieve_evidence", "Evidence"), ("generate_report", "Report")), 1):
            event = actions.get(action)
            phases.append(PhaseStatus(phase=number, name=name,
                status="completed" if event and event.result in {"completed", "updated", "sufficient", "follow_up_required"} else "skipped",
                error=None if not event or event.result != "failed" else "action failed"))

    diagnosis_out = None
    if state.diagnosis_result is not None:
        diag = state.diagnosis_result
        features = {
            name: FeatureScoreOut(
                name=feat.name,
                score_numeric=feat.score_numeric,
                score_label=feat.score_label,
            )
            for name, feat in diag.clinical_features.items()
        }
        diagnosis_out = DiagnosisResultOut(
            diagnosis=DiagnosisInfoOut(
                prediction=diag.diagnosis.prediction,
                confidence=diag.diagnosis.confidence,
                fusion_score=state.classification.get("fusion_score") if hasattr(state, "classification") else None,
                fusion_weights=state.classification.get("fusion_weights") if hasattr(state, "classification") else None,
            ),
            probabilities=diag.probabilities,
            melanoma_probability=diag.probabilities.get("melanoma"),
            non_melanoma_probability=diag.probabilities.get(
                "non_melanoma", diag.probabilities.get("not_melanoma")
            ),
            classification_threshold=diag.classification_threshold,
            measurements=diag.measurements,
            clinical_features=features,
            clinical_interpretations=diag.clinical_interpretations,
            segmentation=SegmentationInfoOut(
                status=diag.segmentation.status,
                mask_url=_output_url(diag.segmentation.mask_path, "masks"),
                overlay_url=_output_url(diag.segmentation.overlay_path, "masks"),
                area_px=diag.segmentation.area_px,
                perimeter_px=diag.segmentation.perimeter_px,
            ),
            explainability=ExplainabilityInfoOut(
                attention_inside_lesion=diag.explainability.attention_inside_lesion,
                attention_outside_lesion=diag.explainability.attention_outside_lesion,
                centroid_distance=diag.explainability.centroid_distance,
                mask_cam_iou=diag.explainability.mask_cam_iou,
            ),
            preprocessing=PreprocessingInfoOut(
                hair_removal=diag.preprocessing.hair_removal,
                illumination_normalization=diag.preprocessing.illumination_normalization,
                resized_for_preprocessing=diag.preprocessing.resized_for_preprocessing,
                original_size=diag.preprocessing.original_size,
                working_size=diag.preprocessing.working_size,
            ),
            pipeline=PipelineInfoOut(
                classification_model=diag.pipeline.classification_model,
                segmentation_model=diag.pipeline.segmentation_model,
                feature_extractor=diag.pipeline.feature_extractor,
                pipeline_version=diag.pipeline.pipeline_version,
                classification_threshold=(
                    diag.pipeline.classification_threshold
                    if diag.pipeline.classification_threshold is not None
                    else diag.classification_threshold
                ),
            ),
            metadata=MetadataInfoOut(
                timestamp=diag.metadata.timestamp,
                image_id=diag.metadata.request_id or state.analysis_id,
                image_path=getattr(diag.metadata, "image_path", None) or str(UPLOADS_DIR / f"{state.analysis_id}.png"),
            ),
            processing_status=diag.processing_status,
            warnings=diag.warnings,
        )

    # Scale calibration
    scale_cal_out = None
    if diagnosis_out and state.diagnosis_result and state.diagnosis_result.scale_calibration:
        sc = state.diagnosis_result.scale_calibration
        scale_cal_out = ScaleCalibrationOut(
            pixels_per_mm=sc.pixels_per_mm,
            method=sc.method,
            confidence=sc.confidence,
            reference_type=sc.reference_type,
            reference_diameter_px=sc.reference_diameter_px,
            reference_bbox_px=sc.reference_bbox_px,
            reference_diameter_mm=sc.reference_diameter_mm,
            detected=sc.detected,
            calibration_confidence=sc.calibration_confidence,
            calibration_valid=sc.calibration_valid,
            calibration_method=sc.calibration_method,
            reference_object_type=sc.reference_object_type,
            reference_length_px=sc.reference_length_px,
            reference_length_mm=sc.reference_length_mm,
            calibration_reason=sc.calibration_reason,
            scale_region=sc.scale_region,
            orientation=sc.orientation,
            angle_degrees=sc.angle_degrees,
            interval_mm=sc.interval_mm,
            tick_positions_px=sc.tick_positions_px,
            tick_spacing_px=sc.tick_spacing_px,
            validated_tick_count=sc.validated_tick_count,
            reference_points_px=sc.reference_points_px,
            reprojection_error_px=sc.reprojection_error_px,
            calibration_uncertainty=sc.calibration_uncertainty,
            warnings=sc.warnings,
            homography=sc.homography,
            axis_endpoints_px=sc.axis_endpoints_px,
            tick_points_px=sc.tick_points_px,
            interval_residuals_px=sc.interval_residuals_px,
        )
        diagnosis_out.scale_calibration = scale_cal_out

    evidence = None
    if state.retrieved_evidence is not None:
        evidence = [MedicalEvidenceOut(
            source=item.source,
            title=item.title,
            relevance_score=item.relevance_score,
            snippet=item.content[:300],
        ) for item in state.retrieved_evidence]

    explanation = None
    if state.explanation_result is not None:
        result = state.explanation_result
        if isinstance(result, dict):
            # Legacy template-mode or fallback dict â€” map generously
            explanation = ExplanationOut(
                summary=result.get("summary", result.get("model_observation", "Explanation unavailable.")),
                reasoning=[s for s in [
                    result.get("literature_context", ""),
                    result.get("model_observation", ""),
                ] if s],
                confidence_assessment="requires-review" if result.get("uncertainty") else "moderate",
                limitations=result.get("uncertainty", []),
                evidence_citations=result.get("evidence_citations", []),
                grad_cam_detail=result.get("grad_cam_detail"),
                flags=result.get("flags", []),
            )
        else:
            # ExplanationResult dataclass from EvidenceGroundedExplanationService
            grad_cam_url = _output_url(
                getattr(state, "grad_cam_saved_path", None), "gradcam_samples"
            )
            # Also check explanation object for grad_cam_url attribute
            if not grad_cam_url and hasattr(result, "grad_cam_url"):
                grad_cam_url = result.grad_cam_url
            explanation = ExplanationOut(
                summary=result.summary,
                reasoning=result.reasoning,
                grad_cam_url=grad_cam_url,
                confidence_assessment=result.confidence_assessment,
                next_steps=result.next_steps,
                limitations=result.limitations,
                evidence_citations=[
                    dict(c) if isinstance(c, dict) else vars(c) if hasattr(c, '__dict__') else c
                    for c in (result.evidence_citations or [])
                ],
                grad_cam_detail=getattr(result, "grad_cam_detail", None),
                flags=getattr(result, "flags", []),
            )

    report = ReportOut()
    if state.report_result is not None and state.report_result.pdf_path:
        report.pdf_url = _output_url(state.report_result.pdf_path, "reports")
    else:
        if REPORTS_DIR.exists():
            matches = sorted(list(REPORTS_DIR.glob(f"{state.analysis_id}*.pdf")), key=os.path.getmtime, reverse=True)
            if matches and matches[0].is_file():
                report.pdf_url = f"/static/outputs/reports/{matches[0].name}"

    evolution_assessment = None
    if "evolution" in state.clinical_context and isinstance(state.clinical_context["evolution"], dict):
        ev_dict = state.clinical_context["evolution"]
        if "status" in ev_dict:
            evolution_assessment = EvolutionOut(
                status=ev_dict.get("status", "unable_to_assess"),
                confidence=ev_dict.get("confidence", 0.0),
                observations=ev_dict.get("observations", []),
                changes=EvolutionChangesOut(**ev_dict.get("changes", {})),
                comparison=EvolutionComparisonOut(**ev_dict.get("comparison", {})),
                limitations=ev_dict.get("limitations", []),
            )

    raw_doc_d = state.clinical_context.get("doctor_diameter_mm") if isinstance(state.clinical_context, dict) else None
    try:
        doc_d_val = float(raw_doc_d) if raw_doc_d is not None and float(raw_doc_d) > 0 else None
    except (TypeError, ValueError):
        doc_d_val = None

    return AnalysisResponse(
        analysis_id=state.analysis_id,
        status=state.overall_status,
        phases=phases,
        diagnosis=diagnosis_out,
        evidence=evidence,
        explanation=explanation,
        report=report,
        evolution_assessment=evolution_assessment,
        original_image_url=original_image_url,
        doctor_diameter_mm=doc_d_val,
        flags=state.flags,
        error_code=state.error_code,
        message=state.user_message,
        retryable=state.retryable,
        execution_trace=state.public_trace() if hasattr(state, "public_trace") else [],
        clinical_questions=getattr(state, "pending_clinical_questions", []),
    )


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError):
    logger.warning("Request validation failed for %s", request.url.path)
    return JSONResponse(status_code=422, content={
        "error_code": "invalid_request",
        "message": "Please provide a supported image file.",
    })


@app.exception_handler(PyMongoError)
async def pymongo_exception_handler(request: Request, exc: PyMongoError):
    mark_db_unavailable(exc)
    logger.warning("MongoDB error handled cleanly for %s: %s", request.url.path, exc)
    msg = "Database service is temporarily unavailable. Please verify connectivity and try again."
    return JSONResponse(status_code=503, content={
        "detail": msg,
        "error_code": "database_unavailable",
        "message": msg,
    })


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled API error for %s", request.url.path)
    return JSONResponse(status_code=500, content={
        "error_code": "internal_error",
        "message": "The request could not be completed. Please try again later.",
    })


@app.get("/")
def root():
    return {"message": "Melanoma Supervisor API", "version": "2.0.0"}


def _extract_record_timestamp(record: Any) -> datetime:
    """Extract a datetime timestamp consistently from a Mongo dict or AnalysisResponse."""
    is_dict = isinstance(record, dict)
    diag = record.get("diagnosis") if is_dict else getattr(record, "diagnosis", None)
    diag_meta = (diag.get("metadata") if isinstance(diag, dict) else getattr(diag, "metadata", None)) if diag else None

    raw_ts = record.get("primary_timestamp") if is_dict else getattr(record, "primary_timestamp", None)
    if not raw_ts:
        raw_ts = diag_meta.get("timestamp") if isinstance(diag_meta, dict) else getattr(diag_meta, "timestamp", None)
    if not raw_ts and is_dict and isinstance(record.get("execution_trace"), list) and record["execution_trace"]:
        first_trace = record["execution_trace"][0]
        if isinstance(first_trace, dict):
            raw_ts = first_trace.get("timestamp")
    if not raw_ts and is_dict:
        raw_ts = record.get("created_at")

    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, str):
        cleaned = raw_ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(cleaned)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except Exception:
            pass
    if is_dict and "_id" in record and hasattr(record["_id"], "generation_time"):
        return record["_id"].generation_time
    return datetime.now(timezone.utc)


def _record_to_analysis_list_item(record: Any) -> AnalysisListItem:
    """Convert either a MongoDB document or an AnalysisResponse into AnalysisListItem."""
    is_dict = isinstance(record, dict)
    diag = record.get("diagnosis") if is_dict else getattr(record, "diagnosis", None)
    diag_meta = (diag.get("metadata") if isinstance(diag, dict) else getattr(diag, "metadata", None)) if diag else None
    diag_info = (diag.get("diagnosis") if isinstance(diag, dict) else getattr(diag, "diagnosis", None)) if diag else None

    analysis_id = record["analysis_id"] if is_dict else record.analysis_id
    status = str((record.get("status") if is_dict else getattr(record, "status", None)) or "completed")
    orig_url = (record.get("original_image_url") if is_dict else getattr(record, "original_image_url", None)) or ""
    image_id = diag_meta.get("image_id") if isinstance(diag_meta, dict) else getattr(diag_meta, "image_id", None)
    image_name = image_id or (Path(orig_url).name if orig_url else None) or analysis_id

    raw_pred = diag_info.get("prediction") if isinstance(diag_info, dict) else getattr(diag_info, "prediction", None)
    if raw_pred:
        prediction = str(raw_pred)
    elif status in ("failed", "error"):
        prediction = "Analysis Failed"
    elif status == "image_quality_insufficient":
        prediction = "Quality Insufficient"
    elif status == "segmentation_failed":
        prediction = "Segmentation Failed"
    else:
        prediction = status.replace("_", " ").title() if status else "Unknown"

    raw_conf = (diag_info.get("confidence", 0.0) if isinstance(diag_info, dict) else getattr(diag_info, "confidence", 0.0)) if diag_info else 0.0
    try:
        confidence = float(raw_conf) if raw_conf is not None else 0.0
    except (ValueError, TypeError):
        confidence = 0.0

    return AnalysisListItem(
        analysis_id=analysis_id,
        image_name=image_name,
        prediction=prediction,
        confidence=confidence,
        timestamp=_extract_record_timestamp(record),
        status=status,
        upload_count=max(1, len(record.get("uploaded_images") or [])) if is_dict else max(1, len(getattr(record, "uploaded_images", []) or [])),
        patient_id=record.get("patient_id") if is_dict else getattr(record, "patient_id", None),
        patient_name=record.get("patient_name") if is_dict else getattr(record, "patient_name", None),
    )


def _iter_in_memory_records(
    user_id: str,
    patient_id: Optional[str] = None,
    exclude_statuses: tuple[str, ...] = (),
) -> list[AnalysisResponse]:
    """Return owned records from in-memory store, optionally filtered by patient ID and status."""
    clean_pid = patient_id.strip().lower() if patient_id else None
    matches: list[AnalysisResponse] = []
    for analysis in analyses_store.values():
        if getattr(analysis, "user_id", None) != user_id:
            continue
        status = getattr(analysis, "status", "completed") or "completed"
        if exclude_statuses and status in exclude_statuses:
            continue
        if clean_pid is not None:
            rec_pid = (getattr(analysis, "patient_id", None) or "").strip().lower()
            if rec_pid != clean_pid:
                continue
        matches.append(analysis)
    matches.sort(key=_extract_record_timestamp)
    return matches


@app.get("/health")
@app.get("/api/health")
async def health():
    db = get_db()
    mongo_status = await ping_db(timeout_seconds=5.0) if db is not None else False
    count = len(analyses_store)
    if mongo_status and db is not None:
        try:
            count = await db["analyses"].count_documents({})
        except PyMongoError as e:
            mark_db_unavailable(e)
            mongo_status = False
        except Exception:
            pass
    return {
        "status": "healthy",
        "models_loaded": bool(
            _supervisor_instance is not None
            and _supervisor_instance.vision._engine is not None
        ),
        "model_checkpoints_available": _models_available(),
        "mongodb_connected": mongo_status,
        "mongodb_diagnostics": get_db_diagnostics(),
        "analyses_count": count,
    }


@app.get("/api/analyses", response_model=list[AnalysisListItem])
async def list_analyses(current_user: dict = Depends(get_current_user)):
    db = get_db()
    items = []
    user_id = str(current_user.get("id") or current_user.get("_id", ""))
    if db is not None:
        try:
            query = {"user_id": _user_id_filter(user_id)}
            cursor = db["analyses"].find(query).sort("_id", -1)
            async for doc in cursor:
                try:
                    items.append(_record_to_analysis_list_item(doc))
                except Exception as e:
                    logger.warning(f"Skipping document {doc.get('analysis_id')} due to parse error: {e}")
            return items
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable in list_analyses, falling back to in-memory store: {e}")
        except Exception as e:
            logger.error(f"MongoDB error in list_analyses: {e}")

    items = [_record_to_analysis_list_item(rec) for rec in _iter_in_memory_records(user_id)]
    return sorted(items, key=lambda item: item.timestamp, reverse=True)


@app.get("/api/analyses/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis(
    analysis_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Return a single analysis. Only the owning user may access it."""
    user_id = str(current_user.get("id") or current_user.get("_id", ""))
    db = get_db()
    if db is not None:
        try:
            doc = await db["analyses"].find_one({"analysis_id": analysis_id})
            if doc:
                # Enforce ownership: if the document has a user_id it MUST match.
                doc_owner = str(doc.get("user_id", ""))
                if doc_owner and doc_owner != user_id:
                    raise HTTPException(status_code=404, detail={
                        "error_code": "analysis_not_found",
                        "message": "Analysis not found.",
                    })

                # If still running, return a clean running response without generating report
                if doc.get("status") in ("running", "pending"):
                    mem = analyses_store.get(analysis_id)
                    if mem and getattr(mem, "status", None) == "running":
                        return mem
                    return AnalysisResponse(
                        analysis_id=analysis_id,
                        status=doc.get("status") or "running",
                        phases=[PhaseStatus(**p) for p in (doc.get("phases") or [])] if doc.get("phases") else [
                            PhaseStatus(phase=1, name="Diagnosis", status="running"),
                            PhaseStatus(phase=2, name="Medical Evidence", status="pending"),
                            PhaseStatus(phase=3, name="Explanation", status="pending"),
                            PhaseStatus(phase=4, name="Report Generation", status="pending"),
                        ],
                        original_image_url=doc.get("original_image_url"),
                        primary_timestamp=doc.get("primary_timestamp"),
                        uploaded_images=doc.get("uploaded_images") or [],
                        patient_id=doc.get("patient_id"),
                        patient_name=doc.get("patient_name"),
                        flags=doc.get("flags") or [],
                    )

                pdf_url = _ensure_pdf_report(doc)
                if pdf_url:
                    if not doc.get("report") or not isinstance(doc["report"], dict):
                        doc["report"] = {}
                    if doc["report"].get("pdf_url") != pdf_url:
                        doc["report"]["pdf_url"] = pdf_url
                        try:
                            await db["analyses"].update_one(
                                {"analysis_id": analysis_id},
                                {"$set": {"report.pdf_url": pdf_url}}
                            )
                        except Exception as update_err:
                            logger.warning(f"Could not update synced pdf_url in DB: {update_err}")
                return AnalysisResponse(**doc)
        except HTTPException:
            raise
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable in get_analysis, checking in-memory store: {e}")
        except Exception as e:
            logger.error(f"MongoDB error in get_analysis: {e}")

    # In-memory fallback â€” also check ownership
    analysis = analyses_store.get(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail={
            "error_code": "analysis_not_found",
            "message": "Analysis not found.",
        })
    # If the in-memory record was saved with a user_id, verify it
    stored_owner = getattr(analysis, 'user_id', None)
    if stored_owner and stored_owner != user_id:
        raise HTTPException(status_code=404, detail={
            "error_code": "analysis_not_found",
            "message": "Analysis not found.",
        })
    pdf_url = _ensure_pdf_report(analysis)
    if pdf_url and hasattr(analysis, "report"):
        analysis.report.pdf_url = pdf_url
    return analysis


@app.get("/api/analyses/{analysis_id}/pdf")
async def get_analysis_pdf(
    analysis_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Generate or retrieve the PDF report file for an analysis."""
    user_id = str(current_user.get("id") or current_user.get("_id", ""))
    db = get_db()
    doc = None
    if db is not None:
        try:
            doc = await db["analyses"].find_one({"analysis_id": analysis_id})
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable in get_analysis_pdf, checking in-memory store: {e}")
        except Exception as e:
            logger.error(f"MongoDB error in get_analysis_pdf: {e}")

    if not doc:
        mem_analysis = analyses_store.get(analysis_id)
        if mem_analysis:
            doc = mem_analysis.model_dump(mode="json") if hasattr(mem_analysis, "model_dump") else vars(mem_analysis)

    if not doc:
        raise HTTPException(status_code=404, detail={
            "error_code": "analysis_not_found",
            "message": "Analysis not found.",
        })

    doc_owner = doc.get("user_id", "")
    if doc_owner and doc_owner != user_id:
        raise HTTPException(status_code=404, detail={
            "error_code": "analysis_not_found",
            "message": "Analysis not found.",
        })

    if doc.get("status") in ("running", "pending"):
        raise HTTPException(status_code=409, detail={
            "error_code": "analysis_still_running",
            "message": "The analysis is still running. Please wait for it to complete.",
        })

    pdf_url = _ensure_pdf_report(doc)
    if not pdf_url:
        raise HTTPException(status_code=500, detail={
            "error_code": "report_generation_failed",
            "message": "We couldn't generate the report right now. Please try again.",
        })

    if db is not None and (not doc.get("report") or doc.get("report", {}).get("pdf_url") != pdf_url):
        try:
            await db["analyses"].update_one(
                {"analysis_id": analysis_id},
                {"$set": {"report.pdf_url": pdf_url}}
            )
        except Exception:
            pass

    clean_rel = pdf_url.replace("/static/", "").replace("/", os.sep)
    file_path = PROJECT_ROOT / clean_rel
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="PDF report file not found on server.")

    return FileResponse(
        path=str(file_path),
        filename=f"MelaDetect_Report_{analysis_id[:8]}.pdf",
        media_type="application/pdf",
    )


@app.post("/api/preprocess", response_model=PreprocessResponse)
async def preprocess_image(file: UploadFile = File(...)):
    """Run hair-removal preprocessing and return a before/after comparison."""
    preview_id = str(uuid.uuid4())[:8]
    extension = Path(file.filename or "").suffix.lower()
    if file.content_type not in ALLOWED_MIME_TYPES or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail={
            "error_code": "unsupported_format",
            "message": "Unsupported image format.",
        })

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={
            "error_code": "file_too_large",
            "message": "Image file is too large.",
        })

    try:
        with Image.open(io.BytesIO(contents)) as candidate:
            candidate.verify()
        with Image.open(io.BytesIO(contents)) as candidate:
            image = candidate.convert("RGB")
            image_array = np.asarray(image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail={
            "error_code": "image_decode_failed",
            "message": "The selected file is not a readable image.",
        })

    # Save original for comparison
    orig_path = UPLOADS_DIR / f"{preview_id}_original.png"
    Image.fromarray(image_array).save(orig_path, format="PNG")

    # Run hair removal only
    from src.engine.preprocessing import DermoscopyPreprocessor
    preprocessor = DermoscopyPreprocessor(
        hair_removal=True, illumination_normalization=False,
    )
    preprocessed = await run_in_threadpool(preprocessor.process, image_array)

    # Detect hair pixels by comparing original and preprocessed
    import cv2
    gray_orig = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray_orig, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    hair_pixel_count = int((hair_mask > 0).sum())
    hair_detected = hair_pixel_count > 500  # meaningful threshold

    # Save preprocessed image
    preproc_path = UPLOADS_DIR / f"{preview_id}_preprocessed.png"
    Image.fromarray(preprocessed).save(preproc_path, format="PNG")

    return PreprocessResponse(
        preprocessed_url=f"/static/uploads/{preproc_path.name}",
        hair_detected=hair_detected,
        hair_pixel_count=hair_pixel_count,
        original_url=f"/static/uploads/{orig_path.name}",
    )


_PATIENT_HISTORY_EXCLUDED_STATUSES = (
    "failed", "error", "image_quality_insufficient", "segmentation_failed", "running", "pending"
)


def _record_to_history_entry(record: Any, clean_id: str) -> tuple[dict, list[str]]:
    """Build a normalized patient history visit entry and locate its on-disk image files."""
    is_dict = isinstance(record, dict)
    hist_aid = record.get("analysis_id") if is_dict else getattr(record, "analysis_id", None)
    raw_diag = record.get("diagnosis") if is_dict else getattr(record, "diagnosis", None)
    diag = (
        raw_diag
        if isinstance(raw_diag, dict)
        else (raw_diag.model_dump(mode="json") if hasattr(raw_diag, "model_dump") else {})
    )
    cc = (
        (record.get("clinical_context") or {})
        if is_dict
        else (getattr(record, "_clinical_context", None) or {})
    )
    doc_d = record.get("doctor_diameter_mm") if is_dict else getattr(record, "doctor_diameter_mm", None)
    if doc_d is None and isinstance(cc, dict):
        doc_d = cc.get("doctor_diameter_mm")

    lesion_meas = (diag.get("measurements") or {}).get("lesion", {}) if isinstance(diag, dict) else {}
    diag_info = diag.get("diagnosis") or {} if isinstance(diag, dict) else {}
    ev_assess = record.get("evolution_assessment") if is_dict else getattr(record, "evolution_assessment", None)
    if ev_assess is not None and hasattr(ev_assess, "model_dump"):
        ev_assess = ev_assess.model_dump(mode="json")

    valid_aid = isinstance(hist_aid, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]+", hist_aid))
    found_paths: list[str] = []
    main_image_path: Optional[str] = None
    if valid_aid:
        cand_paths = sorted(UPLOADS_DIR.glob(f"{hist_aid}_hist_*.png"))
        main_file = UPLOADS_DIR / f"{hist_aid}.png"
        if main_file.is_file():
            main_image_path = str(main_file)
        cand_paths.append(main_file)
        found_paths = [str(p) for p in cand_paths if p.is_file()]

    entry = {
        "analysis_id": hist_aid,
        "patient_id": clean_id,
        "timestamp": _extract_record_timestamp(record).isoformat(),
        "image_path": main_image_path,
        "doctor_diameter_mm": doc_d,
        "diameter_mm": lesion_meas.get("diameter_mm") if isinstance(lesion_meas, dict) else None,
        "prediction": diag_info.get("prediction") if isinstance(diag_info, dict) else None,
        "diagnosis": diag,
        "evolution_assessment": ev_assess,
        "clinical_context": cc,
    }
    stored_images = record.get("uploaded_images") if is_dict else getattr(record, "uploaded_images", [])
    metadata_by_name = {
        Path(image["image_url"]).name: image
        for raw in (stored_images or [])
        if isinstance(image := (raw.model_dump(mode="json") if hasattr(raw, "model_dump") else raw), dict)
        and image.get("image_url")
    }
    entry["images"] = []
    for path in found_paths:
        metadata = metadata_by_name.get(Path(path).name, {})
        is_primary = path == main_image_path
        timestamp = metadata.get("timestamp") if metadata else (entry["timestamp"] if is_primary else None)
        entry["images"].append({
            **metadata,
            "image_path": path,
            "image_url": f"/static/uploads/{Path(path).name}",
            "image_name": metadata.get("image_name") or Path(path).name,
            "analysis_id": hist_aid,
            "source": "patient_history",
            "role": metadata.get("role") or ("primary" if is_primary else "additional"),
            "timestamp": timestamp,
            "timeline_status": metadata.get("timeline_status") or ("recorded" if timestamp else "skipped"),
        })
    return entry, found_paths


async def _load_patient_history(user_id: str, patient_id: str) -> tuple[list[str], list[dict]]:
    """Load every usable visit and image owned by this user for this exact patient."""
    clean_id = patient_id.strip()
    if not user_id or not clean_id:
        return [], []

    image_paths: list[str] = []
    history: list[dict] = []
    db = get_db()
    if db is not None:
        try:
            cursor = db["analyses"].find({
                "user_id": _user_id_filter(user_id),
                "patient_id": {"$regex": f"^{re.escape(clean_id)}$", "$options": "i"},
                "status": {"$nin": list(_PATIENT_HISTORY_EXCLUDED_STATUSES)},
            }).sort("_id", 1)
            async for doc in cursor:
                entry, paths = _record_to_history_entry(doc, clean_id)
                history.append(entry)
                image_paths.extend(paths)
            return list(dict.fromkeys(image_paths)), history
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable loading patient history, using in-memory fallback: {e}")
        except Exception as e:
            logger.warning(f"MongoDB error loading patient history, using in-memory fallback: {e}")

    for rec in _iter_in_memory_records(
        user_id, patient_id=clean_id, exclude_statuses=_PATIENT_HISTORY_EXCLUDED_STATUSES
    ):
        entry, paths = _record_to_history_entry(rec, clean_id)
        history.append(entry)
        image_paths.extend(paths)
    return list(dict.fromkeys(image_paths)), history


async def _save_analysis(
    analysis: AnalysisResponse,
    user_id: str = "",
    patient_id: Optional[str] = None,
    patient_name: Optional[str] = None,
    clinical_context: Optional[dict] = None,
):
    if user_id:
        setattr(analysis, "user_id", user_id)
    cleaned_cc = {
        key: value for key, value in (clinical_context or {}).items()
        if key not in {"history", "patient_history", "patient_id", "historical_timestamps", "current_timestamp", "image_timestamps", "image_sources"}
    }
    setattr(analysis, "_clinical_context", cleaned_cc)
    analyses_store[analysis.analysis_id] = analysis

    db = get_db()
    if db is not None:
        try:
            doc = analysis.model_dump(mode='json')
            # Persist this visit's observations without recursively copying prior visits.
            doc["clinical_context"] = cleaned_cc
            if user_id:
                doc["user_id"] = user_id
            if patient_id:
                doc["patient_id"] = patient_id.strip()
            if patient_name:
                doc["patient_name"] = patient_name.strip()
            await db["analyses"].update_one(
                {"analysis_id": analysis.analysis_id},
                {"$set": doc},
                upsert=True
            )
            if analysis.uploaded_images:
                await db["uploads"].bulk_write([
                    UpdateOne(
                        {"upload_id": image.upload_id, "user_id": user_id},
                        {"$set": {
                            **image.model_dump(mode="json"),
                            "analysis_id": analysis.analysis_id,
                            "user_id": user_id,
                            "patient_id": patient_id or None,
                            "record_type": "upload",
                        }},
                        upsert=True,
                    )
                    for image in analysis.uploaded_images
                ], ordered=False)
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable saving analysis {analysis.analysis_id}; kept in-memory: {e}")
        except Exception as e:
            logger.error(f"Failed to save analysis {analysis.analysis_id} to MongoDB: {e}")

def _resolve_uploaded_timeline(entry: Any, reference_now: datetime) -> Optional[str]:
    """Convert a per-image timeline entry (`date`, `months`, `years`, or `none`) to an ISO timestamp."""
    if not entry:
        return None
    if isinstance(entry, str):
        raw = entry.strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except ValueError:
            return None
    if not isinstance(entry, dict):
        return None

    mode = str(entry.get("mode") or "none").strip().lower()
    raw_val = entry.get("value")
    if mode in ("", "none", "skip"):
        return None
    if mode == "date":
        if not raw_val:
            return None
        try:
            dt = datetime.fromisoformat(str(raw_val).strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except ValueError:
            return None
    if mode in ("months", "years"):
        try:
            amount = float(raw_val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(amount) or amount < 0 or amount > (100 if mode == "years" else 1200):
            return None
        days = amount * (365.25 if mode == "years" else 30.4375)
        return (reference_now - timedelta(days=days)).isoformat()
    return None


def _validate_uploaded_timeline(entry: Any, reference_now: datetime, *, primary: bool = False) -> tuple[Optional[str], str]:
    """Require an explicit date/age or skip for additional images."""
    mode = str(entry.get("mode", "")).lower() if isinstance(entry, dict) else ""
    if primary and (entry is None or mode in ("none", "now", "skip") or entry == {}):
        return reference_now.isoformat(), "current"
    if isinstance(entry, dict) and mode in ("none", "skip"):
        return None, "skipped"
    timestamp = _resolve_uploaded_timeline(entry, reference_now)
    if timestamp is None or datetime.fromisoformat(timestamp) > reference_now:
        raise HTTPException(status_code=422, detail={
            "error_code": "image_timeline_required",
            "message": "Enter a valid past date or age for each image, or explicitly skip the additional image's timeline.",
        })
    return timestamp, "entered"


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
    historical_files: list[UploadFile] = File(default=[]),
    scale_method: str = Form("auto"),
    scale_reference_mm: Optional[float] = Form(None),
    scale_reference_key: Optional[str] = Form(None),
    clinical_context_json: Optional[str] = Form(None),
    image_timelines_json: Optional[str] = Form(None),
    # Patient context â€” required for researcher/practitioner, ignored for regular users
    patient_id: Optional[str] = Form(None),
    patient_name: Optional[str] = Form(None),
    # Doctor-measured diameter override for the D parameter (privileged users only)
    doctor_diameter_mm: Optional[float] = Form(None),
    current_user: dict = Depends(get_current_user),
):
    """Run the canonical Supervisor Agent workflow for one image/case.
    Requires a valid JWT â€” the authenticated user's ID is attached to the analysis.
    Privileged users (researchers/practitioners) must supply patient_id and patient_name.
    When a patient ID is provided, the patient's full prior history is automatically
    considered when calculating evolution across visits.
    """
    _caller_user_id = str(current_user.get("id") or current_user.get("_id", ""))
    _caller_role = current_user.get("role", "user")
    _is_privileged = _caller_role in PRIVILEGED_ROLES
    _is_test_account = bool(current_user.get("is_test_account", False))

    # Enforce role: only researchers, medical practitioners, and admins can upload images
    if not _is_privileged:
        file_path = UPLOADS_DIR / "temp"
        raise HTTPException(status_code=403, detail={
            "error_code": "access_denied",
            "message": "Only researchers and medical practitioners can upload images.",
        })

    # Enforce patient context for non-test privileged users
    if not _is_test_account:
        if not patient_id or not patient_id.strip():
            raise HTTPException(status_code=422, detail={
                "error_code": "patient_id_required",
                "message": "Researchers and practitioners must provide a patient ID.",
            })
        if not patient_name or not patient_name.strip():
            raise HTTPException(status_code=422, detail={
                "error_code": "patient_name_required",
                "message": "Researchers and practitioners must provide a patient name.",
            })
    if scale_reference_mm is not None and scale_reference_mm <= 0:
        raise HTTPException(status_code=422, detail={
            "error_code": "invalid_scale_reference",
            "message": "Scale reference dimension must be a positive number in millimeters.",
        })

    patient_id = (patient_id or "").strip()
    patient_name = (patient_name or "").strip()
    try:
        clinical_context = json.loads(clinical_context_json) if clinical_context_json else {}
        if not isinstance(clinical_context, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(status_code=422, detail="clinical_context_json must be a JSON object")
    # Stored history is supplied by the server, never by client-selected analysis IDs.
    for key in ("history", "patient_history", "patient_id", "historical_timestamps", "current_timestamp", "image_timestamps", "image_sources"):
        clinical_context.pop(key, None)

    try:
        parsed_timelines = json.loads(image_timelines_json) if image_timelines_json else {}
        if not isinstance(parsed_timelines, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(status_code=422, detail="image_timelines_json must be a JSON object")

    timeline_now = datetime.now(timezone.utc)
    current_timestamp, current_timeline_status = _validate_uploaded_timeline(
        parsed_timelines.get("current"), timeline_now, primary=True,
    )
    raw_hist_timelines = parsed_timelines.get("historical", [])
    if not isinstance(raw_hist_timelines, list) or len(raw_hist_timelines) != len(historical_files or []):
        raise HTTPException(status_code=422, detail={
            "error_code": "image_timeline_required",
            "message": "Choose a timeline or explicitly skip it for every additional image.",
        })
    resolved_history_timelines = [
        _validate_uploaded_timeline(entry, timeline_now) for entry in raw_hist_timelines
    ]
    historical_image_paths, patient_history = [], []
    if patient_id:
        historical_image_paths, patient_history = await _load_patient_history(_caller_user_id, patient_id)
    clinical_context["history"] = clinical_context["patient_history"] = patient_history
    clinical_context["patient_id"] = patient_id
    clinical_context["image_sources"] = {
        image["image_path"]: image
        for entry in patient_history
        for image in entry.get("images", [])
        if image.get("image_path")
    }
    clinical_context["image_timestamps"] = {
        path: image.get("timestamp") for path, image in clinical_context["image_sources"].items()
    }
    clinical_context["current_timestamp"] = current_timestamp

    # Attach doctor-entered diameter if provided (privileged users only)
    if _is_privileged and doctor_diameter_mm is not None and doctor_diameter_mm > 0:
        clinical_context["doctor_diameter_mm"] = doctor_diameter_mm

    analysis_id = str(uuid.uuid4())[:8]
    extension = Path(file.filename or "").suffix.lower()
    if file.content_type not in ALLOWED_MIME_TYPES or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail={
            "error_code": "unsupported_format",
            "message": "Unsupported image format. Please upload a JPEG, JPG, PNG, or WEBP image.",
        })

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={
            "error_code": "file_too_large",
            "message": "Image file is too large. Please upload an image no larger than 10 MB.",
        })

    file_path = UPLOADS_DIR / f"{analysis_id}.png"
    try:
        with Image.open(io.BytesIO(contents)) as candidate:
            candidate.verify()
        with Image.open(io.BytesIO(contents)) as candidate:
            image = candidate.convert("RGB")
            image.save(file_path, format="PNG", optimize=True)
    except (UnidentifiedImageError, OSError, ValueError):
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail={
            "error_code": "image_decode_failed",
            "message": "The selected file is not a readable image. Please choose another image.",
        })

    uploaded_images = [UploadedImageOut(
        upload_id=analysis_id,
        image_name=file.filename or file_path.name,
        image_url=f"/static/uploads/{file_path.name}",
        role="primary",
        timestamp=current_timestamp,
        timeline_status=current_timeline_status,
        uploaded_at=timeline_now.isoformat(),
    )]
    clinical_context["image_sources"][str(file_path)] = {
        **uploaded_images[0].model_dump(mode="json"),
        "analysis_id": analysis_id,
        "source": "current_upload",
    }
    clinical_context["image_timestamps"][str(file_path)] = current_timestamp

    # Process manually uploaded historical files
    uploaded_history_paths = []
    for idx, hfile in enumerate(historical_files or []):
        if not hfile.filename: continue
        hfile_path = UPLOADS_DIR / f"{analysis_id}_hist_{idx}.png"
        try:
            if hfile.content_type not in ALLOWED_MIME_TYPES or Path(hfile.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                raise HTTPException(status_code=415, detail={
                    "error_code": "unsupported_format",
                    "message": "Additional files must be JPEG, JPG, PNG, or WEBP images.",
                })
            hcontents = await hfile.read(MAX_UPLOAD_BYTES + 1)
            if len(hcontents) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail={
                    "error_code": "file_too_large",
                    "message": "Each additional image must be no larger than 10 MB.",
                })
            with Image.open(io.BytesIO(hcontents)) as hcand:
                hcand.verify()
            with Image.open(io.BytesIO(hcontents)) as hcand:
                himg = hcand.convert("RGB")
                himg.save(hfile_path, format="PNG", optimize=True)
            historical_image_paths.append(str(hfile_path))
            uploaded_history_paths.append(hfile_path)
            hist_ts, timeline_status = resolved_history_timelines[idx]
            upload = UploadedImageOut(
                upload_id=f"{analysis_id}_hist_{idx}",
                image_name=hfile.filename,
                image_url=f"/static/uploads/{hfile_path.name}",
                role="additional",
                timestamp=hist_ts,
                timeline_status=timeline_status,
                uploaded_at=timeline_now.isoformat(),
            )
            uploaded_images.append(upload)
            clinical_context["image_timestamps"][str(hfile_path)] = hist_ts
            clinical_context["image_sources"][str(hfile_path)] = {
                **upload.model_dump(mode="json"), "analysis_id": analysis_id, "source": "additional_upload",
            }
        except (HTTPException, UnidentifiedImageError, OSError, ValueError) as exc:
            for path in [file_path, hfile_path, *uploaded_history_paths]:
                path.unlink(missing_ok=True)
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(status_code=400, detail={
                "error_code": "image_decode_failed",
                "message": "An additional file is not a readable image. Please choose another file.",
            })

    if not _models_available():
        file_path.unlink(missing_ok=True)
        for path in uploaded_history_paths:
            path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail={
            "error_code": "models_unavailable",
            "message": "The analysis service is temporarily unavailable. Please try again later.",
        })

    original_image_url = f"/static/uploads/{file_path.name}"

    initial_phases = [
        PhaseStatus(phase=1, name="Diagnosis", status="running"),
        PhaseStatus(phase=2, name="Medical Evidence", status="pending"),
        PhaseStatus(phase=3, name="Explanation", status="pending"),
        PhaseStatus(phase=4, name="Report Generation", status="pending"),
    ]
    running_analysis = AnalysisResponse(
        analysis_id=analysis_id,
        status="running",
        phases=initial_phases,
        original_image_url=original_image_url,
        primary_timestamp=current_timestamp,
        uploaded_images=uploaded_images,
        patient_id=patient_id.strip() if patient_id else None,
        patient_name=(patient_name or "").strip() if patient_name else None,
    )
    setattr(running_analysis, "user_id", _caller_user_id)
    analyses_store[analysis_id] = running_analysis

    # Record initial running status in MongoDB so patient records can show it in progress
    if _is_privileged and patient_id and patient_id.strip():
        db = get_db()
        if db is not None:
            try:
                await db["analyses"].update_one(
                    {"analysis_id": analysis_id},
                    {"$set": {
                        "analysis_id": analysis_id,
                        "user_id": _caller_user_id,
                        "patient_id": patient_id.strip(),
                        "patient_name": (patient_name or "").strip(),
                        "status": "running",
                        "original_image_url": original_image_url,
                        "primary_timestamp": current_timestamp,
                        "uploaded_images": [image.model_dump(mode="json") for image in uploaded_images],
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "phases": [p.model_dump(mode="json") for p in initial_phases],
                        "diagnosis": {
                            "diagnosis": {"prediction": "Still Running...", "confidence": None},
                            "metadata": {
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "image_id": file.filename or analysis_id,
                            },
                        },
                    }},
                    upsert=True,
                )
            except PyMongoError as e:
                mark_db_unavailable(e)
                logger.warning(f"MongoDB unreachable recording running status for {analysis_id}: {e}")
            except Exception as e:
                logger.warning(f"Could not record running status for {analysis_id}: {e}")
    try:
        supervisor = await run_in_threadpool(_get_supervisor)
        state = await run_in_threadpool(
            supervisor.run,
            str(file_path),
            analysis_id=analysis_id,
            save_mask=False,
            scale_method=scale_method,
            scale_reference_mm=scale_reference_mm,
            scale_reference_key=scale_reference_key,
            clinical_context=clinical_context,
            historical_images=historical_image_paths,
        )
        analysis = _workflow_to_response(state, original_image_url)
    except Exception:
        logger.exception("Orchestrator pipeline failed for request %s", analysis_id)
        # Immediately remove the in-memory running stub so no subsequent request
        # returns "running" for a crashed analysis.
        analyses_store.pop(analysis_id, None)
        now = datetime.now()
        analysis = AnalysisResponse(
            analysis_id=analysis_id,
            status="failed",
            phases=[
                PhaseStatus(phase=1, name="Diagnosis", status="failed", started_at=now, completed_at=now, error="Analysis could not be completed."),
                PhaseStatus(phase=2, name="Medical Evidence", status="skipped"),
                PhaseStatus(phase=3, name="Explanation", status="skipped"),
                PhaseStatus(phase=4, name="Report Generation", status="skipped"),
            ],
            original_image_url=original_image_url,
            error_code="pipeline_failed",
            message="Analysis could not be completed. Please try again with a clearer image.",
            retryable=True,
        )

    # If analysis failed, remove the running stub from patient records.
    # Include "segmentation_failed" which is also a terminal non-displayable status.
    _FAILED_STATUSES = ("failed", "error", "image_quality_insufficient", "segmentation_failed")
    if analysis.status in _FAILED_STATUSES:
        db = get_db()
        if db is not None:
            try:
                await db["analyses"].delete_one({"analysis_id": analysis_id})
            except PyMongoError as e:
                mark_db_unavailable(e)
            except Exception:
                pass
        analyses_store.pop(analysis_id, None)
        return analysis

    # Attach patient metadata to the response object so it is persisted
    analysis.primary_timestamp = current_timestamp
    analysis.uploaded_images = uploaded_images
    if _is_privileged and patient_id and patient_id.strip():
        analysis.patient_id = patient_id.strip()
        analysis.patient_name = (patient_name or "").strip() or None

    # Attach doctor-entered diameter to the response for the frontend D section
    if _is_privileged and doctor_diameter_mm is not None and doctor_diameter_mm > 0:
        analysis.doctor_diameter_mm = doctor_diameter_mm

    await _save_analysis(
        analysis,
        user_id=_caller_user_id,
        patient_id=patient_id,
        patient_name=patient_name,
        clinical_context=clinical_context,
    )
    return analysis


# ---------------------------------------------------------------------------
# Cancel / Delete endpoints
# ---------------------------------------------------------------------------

# In-memory cancellation signal: analysis_id -> True means "please cancel"
_cancel_requests: Dict[str, bool] = {}


@app.post("/api/analyses/{analysis_id}/cancel")
async def cancel_analysis(
    analysis_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Request cancellation of a running analysis.

    Sets a cancellation flag that the pipeline polls.  If the analysis is
    already finished (or not found) the call still succeeds gracefully.
    """
    user_id = str(current_user.get("id") or current_user.get("_id", ""))

    # Verify ownership via in-memory store first, then DB
    mem = analyses_store.get(analysis_id)
    if mem:
        owner = getattr(mem, "user_id", None)
        if owner and owner != user_id:
            raise HTTPException(status_code=404, detail={"error_code": "analysis_not_found", "message": "Analysis not found."})
        if getattr(mem, "status", None) not in ("running", "pending"):
            return {"cancelled": False, "message": "Analysis is not running."}
    else:
        db = get_db()
        if db is not None:
            try:
                doc = await db["analyses"].find_one({"analysis_id": analysis_id})
                if doc:
                    doc_owner = str(doc.get("user_id", ""))
                    if doc_owner and doc_owner != user_id:
                        raise HTTPException(status_code=404, detail={"error_code": "analysis_not_found", "message": "Analysis not found."})
                    if doc.get("status") not in ("running", "pending"):
                        return {"cancelled": False, "message": "Analysis is not running."}
            except HTTPException:
                raise
            except PyMongoError as e:
                mark_db_unavailable(e)
                logger.warning(f"MongoDB unreachable in cancel_analysis: {e}")
            except Exception as e:
                logger.warning(f"DB check in cancel_analysis: {e}")

    # Set cancellation flag
    _cancel_requests[analysis_id] = True

    # Update in-memory record immediately so polling clients see the change
    if mem:
        try:
            mem.status = "failed"
            mem.error_code = "cancelled"
            mem.message = "Analysis was cancelled by the user."
        except Exception:
            pass

    # Mark as cancelled in DB
    db = get_db()
    if db is not None:
        try:
            await db["analyses"].delete_one({"analysis_id": analysis_id})
            await db["uploads"].delete_many({"analysis_id": analysis_id})
        except Exception as e:
            logger.warning(f"Could not remove cancelled analysis from DB: {e}")

    # Remove from in-memory store
    analyses_store.pop(analysis_id, None)

    logger.info(f"Analysis {analysis_id} cancelled by user {user_id}")
    return {"cancelled": True, "message": "Analysis cancellation requested."}


@app.delete("/api/analyses/{analysis_id}")
async def delete_analysis(
    analysis_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Permanently delete an analysis record (history entry).

    Removes the record from MongoDB and the in-memory store.  The associated
    upload and output files are NOT deleted (they are referenced in reports).
    """
    user_id = str(current_user.get("id") or current_user.get("_id", ""))
    deleted = False

    # Remove from in-memory store if present and owned
    mem = analyses_store.get(analysis_id)
    if mem:
        owner = getattr(mem, "user_id", None)
        if owner and owner != user_id:
            raise HTTPException(status_code=404, detail={"error_code": "analysis_not_found", "message": "Analysis not found."})
        analyses_store.pop(analysis_id, None)
        deleted = True

    # Remove from MongoDB
    db = get_db()
    if db is not None:
        try:
            # Verify ownership before deleting
            doc = await db["analyses"].find_one({"analysis_id": analysis_id})
            if doc:
                doc_owner = str(doc.get("user_id", ""))
                if doc_owner and doc_owner != user_id:
                    raise HTTPException(status_code=404, detail={"error_code": "analysis_not_found", "message": "Analysis not found."})
                result = await db["analyses"].delete_one({"analysis_id": analysis_id, "user_id": _user_id_filter(user_id)})
                if result.deleted_count:
                    deleted = True
                    await db["uploads"].delete_many({"analysis_id": analysis_id, "user_id": user_id})
                    logger.info(f"Deleted analysis {analysis_id} for user {user_id}")
        except HTTPException:
            raise
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable in delete_analysis: {e}")
            if not deleted:
                raise HTTPException(status_code=503, detail={"error_code": "database_unavailable", "message": "Database unavailable. Could not delete the analysis."})
        except Exception as e:
            logger.error(f"DB error in delete_analysis: {e}")
            if not deleted:
                raise HTTPException(status_code=500, detail={"error_code": "internal_error", "message": "Could not delete the analysis."})

    if not deleted:
        raise HTTPException(status_code=404, detail={"error_code": "analysis_not_found", "message": "Analysis not found."})

    return {"deleted": True, "analysis_id": analysis_id}


# ---------------------------------------------------------------------------
# Patient-scoped endpoints (researcher / practitioner only)
# ---------------------------------------------------------------------------

_PATIENT_VIEW_EXCLUDED_STATUSES = ("failed", "error", "image_quality_insufficient")


def _summarize_patient_records(records: Any) -> list[PatientSummary]:
    """Build deduplicated PatientSummary list from Mongo docs or in-memory AnalysisResponse records."""
    patients_map: dict[str, PatientSummary] = {}
    for rec in records:
        is_dict = isinstance(rec, dict)
        upload_count = max(1, len(rec.get("uploaded_images") or [])) if is_dict else max(1, len(getattr(rec, "uploaded_images", []) or []))
        pid = rec.get("patient_id") if is_dict else getattr(rec, "patient_id", None)
        if not pid or not isinstance(pid, str) or not pid.strip():
            continue
        pid_clean = pid.strip()
        if pid_clean in patients_map:
            existing = patients_map[pid_clean]
            patients_map[pid_clean] = existing.model_copy(update={"upload_count": existing.upload_count + upload_count})
            continue

        item = _record_to_analysis_list_item(rec)
        doc_status = item.status or "completed"
        is_running = (doc_status == "running")
        diag = rec.get("diagnosis") if is_dict else getattr(rec, "diagnosis", None)
        diag_info = (diag.get("diagnosis") if isinstance(diag, dict) else getattr(diag, "diagnosis", None)) if diag else None
        raw_pred = (diag_info.get("prediction") if isinstance(diag_info, dict) else getattr(diag_info, "prediction", None)) if diag_info else None
        pred = "Still Running..." if is_running else raw_pred
        raw_conf = (diag_info.get("confidence", 0.0) if isinstance(diag_info, dict) else getattr(diag_info, "confidence", 0.0)) if diag_info else 0.0
        try:
            conf = float(raw_conf) if raw_conf is not None else None
        except (ValueError, TypeError):
            conf = None

        patients_map[pid_clean] = PatientSummary(
            patient_id=pid_clean,
            patient_name=(rec.get("patient_name") if is_dict else getattr(rec, "patient_name", None)) or "",
            upload_count=upload_count,
            last_upload=item.timestamp,
            last_prediction=pred,
            last_confidence=conf if not is_running else None,
            status=doc_status,
            is_running=is_running,
        )
    return list(patients_map.values())


@app.get("/api/patients/{patient_id}/lookup")
async def lookup_patient(
    patient_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Lookup existing patient name by ID for doctor/practitioner auto-fill."""
    _caller_role = current_user.get("role", "user")
    if _caller_role not in PRIVILEGED_ROLES:
        raise HTTPException(status_code=403, detail="Forbidden: privileged access required.")

    user_id = str(current_user.get("id") or current_user.get("_id", ""))
    clean_id = patient_id.strip()
    if not clean_id:
        return {"found": False, "patient_id": clean_id, "patient_name": ""}

    db = get_db()
    if db is not None:
        try:
            doc = await db["analyses"].find_one(
                {
                    "user_id": _user_id_filter(user_id),
                    "patient_id": {"$regex": f"^{re.escape(clean_id)}$", "$options": "i"},
                    "patient_name": {"$exists": True, "$nin": [None, ""]},
                    "status": {"$nin": list(_PATIENT_VIEW_EXCLUDED_STATUSES)},
                },
                sort=[("_id", -1)],
            )
            if doc and doc.get("patient_name"):
                return {
                    "found": True,
                    "patient_id": doc.get("patient_id") or clean_id,
                    "patient_name": doc["patient_name"],
                }
            return {"found": False, "patient_id": clean_id, "patient_name": ""}
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable in lookup_patient, checking in-memory store: {e}")

    for rec in reversed(_iter_in_memory_records(
        user_id, patient_id=clean_id, exclude_statuses=_PATIENT_VIEW_EXCLUDED_STATUSES
    )):
        if getattr(rec, "patient_name", None):
            return {
                "found": True,
                "patient_id": rec.patient_id or clean_id,
                "patient_name": rec.patient_name,
            }

    return {"found": False, "patient_id": clean_id, "patient_name": ""}


@app.get("/api/patients", response_model=list[PatientSummary])
async def list_patients(current_user: dict = Depends(get_current_user)):
    """Return a deduplicated list of patients uploaded by this practitioner/researcher."""
    _caller_role = current_user.get("role", "user")
    if _caller_role not in PRIVILEGED_ROLES:
        raise HTTPException(status_code=403, detail="Forbidden: privileged access required.")

    user_id = str(current_user.get("id") or current_user.get("_id", ""))
    db = get_db()
    if db is not None:
        try:
            cursor = db["analyses"].find({
                "user_id": _user_id_filter(user_id),
                "status": {"$nin": list(_PATIENT_VIEW_EXCLUDED_STATUSES)},
            }).sort("_id", -1)
            docs = [doc async for doc in cursor]
            return _summarize_patient_records(docs)
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable in list_patients, using in-memory store: {e}")
        except Exception as e:
            logger.error(f"Error fetching patient list: {e}")
            raise HTTPException(status_code=500, detail="Could not retrieve patient list.")

    in_mem = list(reversed(_iter_in_memory_records(
        user_id, exclude_statuses=_PATIENT_VIEW_EXCLUDED_STATUSES
    )))
    return _summarize_patient_records(in_mem)


@app.get("/api/patients/{patient_id}/history", response_model=list[AnalysisListItem])
async def get_patient_history(
    patient_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Return all analyses for a specific patient, oldest-first for timeline display.
    Only the practitioner/researcher who uploaded the analyses can access them.
    """
    _caller_role = current_user.get("role", "user")
    if _caller_role not in PRIVILEGED_ROLES:
        raise HTTPException(status_code=403, detail="Forbidden: privileged access required.")

    user_id = str(current_user.get("id") or current_user.get("_id", ""))
    clean_id = patient_id.strip()
    db = get_db()
    if db is not None:
        try:
            cursor = db["analyses"].find(
                {
                    "user_id": _user_id_filter(user_id),
                    "patient_id": {"$regex": f"^{re.escape(clean_id)}$", "$options": "i"},
                    "status": {"$nin": list(_PATIENT_VIEW_EXCLUDED_STATUSES)},
                }
            ).sort("_id", 1)
            items: list[AnalysisListItem] = []
            async for doc in cursor:
                try:
                    items.append(_record_to_analysis_list_item(doc))
                except Exception as e:
                    logger.warning(f"Skipping doc {doc.get('analysis_id')} in patient history: {e}")
            return items
        except PyMongoError as e:
            mark_db_unavailable(e)
            logger.warning(f"MongoDB unreachable in get_patient_history, using in-memory store: {e}")
        except Exception as e:
            logger.error(f"Error fetching patient history for {patient_id}: {e}")
            raise HTTPException(status_code=500, detail="Could not retrieve patient history.")

    return [
        _record_to_analysis_list_item(rec)
        for rec in _iter_in_memory_records(
            user_id, patient_id=clean_id, exclude_statuses=_PATIENT_VIEW_EXCLUDED_STATUSES
        )
    ]



