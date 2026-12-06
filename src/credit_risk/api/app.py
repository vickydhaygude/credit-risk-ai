"""FastAPI application: real-time and batch scoring with explanations.

    uvicorn credit_risk.api.app:app --host 0.0.0.0 --port 8000
"""


import json
import logging
import threading
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from credit_risk import __version__
from credit_risk.api.schemas import BatchResponse, ScoreResponse, build_applicant_model
from credit_risk.api.security import require_api_key
from credit_risk.config import Config, get_config
from credit_risk.logging_utils import log_event, setup_logging
from credit_risk.monitoring.drift import drift_report, prediction_drift
from credit_risk.service import ScoringService

logger = logging.getLogger("credit_risk.api")
STATIC = Path(__file__).parent / "static"
MAX_BATCH = 1000


class PredictionLog:
    """Append-only JSONL log of scored requests, used for drift monitoring and audit."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, records: list[dict]) -> None:
        if not self.path:
            return
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, default=str) + "\n")

    def tail(self, n: int) -> list[dict]:
        if not self.path or not self.path.exists():
            return []
        with self._lock, open(self.path, encoding="utf-8") as fh:
            return [json.loads(line) for line in deque(fh, maxlen=n)]


def create_app(service: ScoringService | None = None, cfg: Config | None = None) -> FastAPI:
    setup_logging()
    cfg = cfg or get_config()
    service = service or ScoringService(cfg)
    meta = service.meta
    Applicant = build_applicant_model(meta["features"]["numeric"], meta["features"]["categorical"],
                                      meta["feature_catalog"], meta["reference"])
    first_example = next(iter(meta.get("examples", {}).values()), {})

    class ScoreRequest(BaseModel):
        applicant: Applicant  # type: ignore[valid-type]
        include_narrative: bool = Field(False, description="Add a customer-facing paragraph (uses Claude when configured)")

        model_config = {"json_schema_extra": {"examples": [{"applicant": first_example, "include_narrative": False}]}}

    class BatchRequest(BaseModel):
        applicants: list[Applicant] = Field(min_length=1, max_length=MAX_BATCH)  # type: ignore[valid-type]
        include_explanations: bool = True

    registry = CollectorRegistry()
    m_requests = Counter("credit_risk_requests_total", "Scoring requests", ["endpoint", "status"], registry=registry)
    m_latency = Histogram("credit_risk_request_seconds", "Scoring latency", ["endpoint"], registry=registry)
    m_decisions = Counter("credit_risk_decisions_total", "Decisions issued", ["decision", "tier"], registry=registry)
    m_warnings = Counter("credit_risk_data_quality_warnings_total", "Inputs with data-quality warnings", registry=registry)
    m_model = Gauge("credit_risk_model_info", "Serving model", ["version", "champion"], registry=registry)
    m_model.labels(meta["version"], meta["champion"]).set(1)

    plog = PredictionLog(cfg.path(cfg.monitoring.prediction_log) if cfg.monitoring.prediction_log else None)

    app = FastAPI(
        title="Credit Risk AI",
        version=__version__,
        description="Classifies applicants into risk tiers P1-P4, issues an approve / review / decline "
        "recommendation, and explains every decision in plain language.",
    )
    app.state.service = service

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled error", extra={"extra_fields": {"request_id": rid}})
            response = JSONResponse({"detail": "Internal server error", "request_id": rid}, status_code=500)
        response.headers["x-request-id"] = rid
        if request.url.path.startswith("/v1/"):
            log_event(logger, "request", request_id=rid, path=request.url.path, method=request.method,
                      status=response.status_code, ms=round((time.perf_counter() - start) * 1000, 2))
        return response

    def _record(request: Request, applicants: list[dict], results: list[dict]) -> None:
        now = datetime.now(UTC).isoformat()
        feats = service.input_features
        rows = []
        for a, r in zip(applicants, results):
            m_decisions.labels(r["decision"], r["risk_tier"]).inc()
            if r["data_quality_warnings"]:
                m_warnings.inc()
            rows.append({
                "ts": now, "request_id": request.state.request_id, "model_version": r["model_version"],
                "applicant_id": a.get("applicant_id"), "inputs": {f: a.get(f) for f in feats},
                "risk_tier": r["risk_tier"], "decision": r["decision"],
                "high_risk_probability": r["high_risk_probability"],
            })
        try:
            plog.write(rows)
        except OSError:
            logger.exception("Failed to write prediction log")

    # ------------------------------------------------------------------ routes
    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(STATIC / "index.html")

    @app.get("/health/live", tags=["ops"])
    def live():
        return {"status": "ok"}

    @app.get("/health/ready", tags=["ops"])
    def ready():
        return {"status": "ready", "model_version": service.version}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/model", tags=["model"], dependencies=[Depends(require_api_key)])
    def model_info():
        m = service.meta
        return {
            "version": m["version"], "champion": m["champion"], "trained_at": m["trained_at"],
            "classes": m["classes"], "class_labels": cfg.decision.labels,
            "features": m["features"], "test_metrics": m["test_results"][m["champion"]],
            "model_comparison": {k: {"test_f1_macro": v["f1_macro"], "test_high_risk_auc": v["high_risk"]["roc_auc"]}
                                 for k, v in m["test_results"].items()},
            "global_importance": dict(list(m["global_importance"].items())[:15]),
            "decision_policy": cfg.decision.model_dump(),
            "narrative_llm_available": service.narrator.available,
        }

    @app.get("/v1/model/schema", tags=["model"], dependencies=[Depends(require_api_key)])
    def model_schema():
        m = service.meta
        ref = m["reference"]
        fields = []
        for f in m["features"]["numeric"] + m["features"]["categorical"]:
            entry = {"name": f, **m["feature_catalog"].get(f, {})}
            if f == "EDUCATION":  # ordinal-encoded inside the model, but submitted as text
                median = ref["numeric"].get(f, {}).get("median")
                typical = next((k for k, v in cfg.features.education_ordinal.items() if v == median), None)
                entry.update(type="category", typical=typical, options=list(cfg.features.education_ordinal))
            elif f in ref["numeric"]:
                entry.update(type="number", typical=ref["numeric"][f]["median"])
            else:
                entry.update(type="category", typical=ref["categorical"][f]["mode"],
                             options=sorted(k for k in ref["categorical"][f]["expected"] if k != "__missing__"))
            fields.append(entry)
        imp = m["global_importance"]
        fields.sort(key=lambda e: -imp.get(e["name"], 0))
        return {"fields": fields, "examples": m.get("examples", {})}

    @app.post("/v1/score", response_model=ScoreResponse, tags=["scoring"], dependencies=[Depends(require_api_key)])
    async def score(request: Request, body: ScoreRequest):
        start = time.perf_counter()
        applicant = body.applicant.model_dump()
        try:
            with m_latency.labels("score").time():
                result = (await run_in_threadpool(service.score, [applicant], explain=True,
                                                  narrative=body.include_narrative))[0]
        except Exception:
            m_requests.labels("score", "error").inc()
            raise
        m_requests.labels("score", "ok").inc()
        result["applicant_id"] = applicant.get("applicant_id")
        _record(request, [applicant], [result])
        return {"request_id": request.state.request_id,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2), "result": result}

    @app.post("/v1/score/batch", response_model=BatchResponse, tags=["scoring"], dependencies=[Depends(require_api_key)])
    async def score_batch(request: Request, body: BatchRequest):
        start = time.perf_counter()
        applicants = [a.model_dump() for a in body.applicants]
        with m_latency.labels("batch").time():
            results = await run_in_threadpool(service.score, applicants, explain=body.include_explanations)
        m_requests.labels("batch", "ok").inc()
        for a, r in zip(applicants, results):
            r["applicant_id"] = a.get("applicant_id")
        _record(request, applicants, results)
        return {"request_id": request.state.request_id, "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "count": len(results), "results": results}

    @app.get("/v1/monitoring/drift", tags=["monitoring"], dependencies=[Depends(require_api_key)])
    def drift(last_n: int = 5000):
        if not 1 <= last_n <= 100_000:
            raise HTTPException(422, "last_n must be between 1 and 100000")
        rows = [r for r in plog.tail(last_n) if r.get("model_version") == service.version]
        if len(rows) < 50:
            return {"status": "insufficient_data", "rows": len(rows), "min_rows": 50}
        frame = pd.DataFrame([r["inputs"] for r in rows])
        cleaned = service.pipeline.named_steps["clean"].transform(frame)
        mon = cfg.monitoring
        return {
            "model_version": service.version,
            "features": drift_report(service.meta["reference"], cleaned, mon.psi_warn, mon.psi_alert),
            "predictions": prediction_drift(service.meta["reference"]["prediction_distribution"],
                                            [r["risk_tier"] for r in rows], mon.psi_warn, mon.psi_alert),
        }

    @app.post("/v1/admin/reload", tags=["ops"], dependencies=[Depends(require_api_key)])
    def reload(version: str | None = Body(None, embed=True)):
        """Hot-swap to the promoted (or a named) model version without downtime."""
        try:
            service.load(version)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        m_model.clear()
        m_model.labels(service.meta["version"], service.meta["champion"]).set(1)
        return {"status": "reloaded", "model_version": service.version,
                "note": "schema changes take effect after a restart"}

    return app


def __getattr__(name: str):
    # Lazily build the module-level `app` so importing this module (e.g. in tests) has no side effects.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
