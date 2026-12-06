"""FastAPI application: scoring, explanations, decision history, model governance and the web frontend.

    uvicorn credit_risk.api.app:app --host 0.0.0.0 --port 8000
"""

import io
import logging
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from fastapi import Body, Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from credit_risk import __version__
from credit_risk.api.schemas import BatchResponse, ScoreResponse, build_applicant_model
from credit_risk.api.security import require_api_key
from credit_risk.config import PROJECT_ROOT, Config, get_config
from credit_risk.logging_utils import log_event, setup_logging
from credit_risk.models.registry import list_versions
from credit_risk.monitoring.drift import drift_report, prediction_drift
from credit_risk.service import ScoringService
from credit_risk.store import DecisionStore

logger = logging.getLogger("credit_risk.api")
STATIC = Path(__file__).parent / "static"
MAX_BATCH = 1000
MAX_UPLOAD_ROWS = 10_000
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
DECISIONS = {"APPROVE", "MANUAL_REVIEW", "DECLINE"}


def _read_upload(name: str, data: bytes) -> pd.DataFrame:
    suffix = Path(name or "").suffix.lower()
    buf = io.BytesIO(data)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(buf)
    if suffix == ".csv":
        return pd.read_csv(buf)
    if suffix == ".parquet":
        return pd.read_parquet(buf)
    raise HTTPException(415, f"Unsupported file type {suffix or '(none)'}; use .csv, .xlsx or .parquet")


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

    store = DecisionStore(cfg.path(cfg.monitoring.decision_store))

    app = FastAPI(
        title="Credit Risk AI",
        version=__version__,
        description="Classifies applicants into risk tiers P1-P4, issues an approve / review / decline "
        "recommendation, and explains every decision in plain language.",
    )
    app.state.service = service
    app.state.store = store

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

    def _record(request: Request, applicants: list[dict], results: list[dict], channel: str) -> None:
        now = datetime.now(UTC).isoformat()
        feats = service.input_features
        rows = []
        for a, r in zip(applicants, results):
            m_decisions.labels(r["decision"], r["risk_tier"]).inc()
            if r["data_quality_warnings"]:
                m_warnings.inc()
            ex = r.get("explanation") or {}
            rows.append({
                "ts": now, "request_id": request.state.request_id, "channel": channel,
                "model_version": r["model_version"], "applicant_id": r.get("applicant_id"),
                "risk_tier": r["risk_tier"], "risk_label": r["risk_label"], "decision": r["decision"],
                "high_risk_probability": r["high_risk_probability"], "risk_index": r["risk_index"],
                "summary": ex.get("summary"),
                "reasons": [{k: x[k] for k in ("label", "display_value", "typical_value", "text")}
                            for x in ex.get("reasons", [])],
                "warnings": r["data_quality_warnings"],
                "inputs": {f: _jsonable(a.get(f)) for f in feats},
            })
        try:
            store.insert_many(rows)
        except Exception:
            logger.exception("Failed to record decisions")

    # ------------------------------------------------------------------ ops
    @app.get("/health/live", tags=["ops"])
    def live():
        return {"status": "ok"}

    @app.get("/health/ready", tags=["ops"])
    def ready():
        return {"status": "ready", "model_version": service.version}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    # ------------------------------------------------------------------ model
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

    @app.get("/v1/model/report", tags=["model"], dependencies=[Depends(require_api_key)])
    def model_report():
        """Everything the governance pages need: CV/test metrics, selection, fairness, drivers."""
        m = service.meta
        cat = m["feature_catalog"]
        return {
            "version": m["version"], "champion": m["champion"], "trained_at": m["trained_at"],
            "training_seconds": m.get("training_seconds"), "classes": m["classes"],
            "class_labels": cfg.decision.labels, "high_risk_classes": cfg.decision.high_risk_classes,
            "cv_results": m["cv_results"], "test_results": m["test_results"],
            "test_decision_mix": m["test_decision_mix"], "fairness": m["fairness"],
            "data": m["data"], "selection_report": m["selection_report"],
            "global_importance": [{"feature": f, "label": cat.get(f, {}).get("label", f), "share": v}
                                  for f, v in m["global_importance"].items()],
            "config": {"features": m["config"]["features"], "training": {k: v for k, v in m["config"]["training"].items()
                                                                          if k != "candidates"}},
            "decision_policy": cfg.decision.model_dump(),
            "environment": m["environment"], "model_sha256": m["model_sha256"],
            "reference_prediction_distribution": m["reference"]["prediction_distribution"],
        }

    @app.get("/v1/model/versions", tags=["model"], dependencies=[Depends(require_api_key)])
    def model_versions():
        import json

        root = cfg.path(cfg.artifacts.root)
        out = []
        for v in reversed(list_versions(root)):
            m = json.loads((root / v / "metadata.json").read_text())
            t = m["test_results"][m["champion"]]
            out.append({"version": v, "champion": m["champion"], "trained_at": m["trained_at"],
                        "f1_macro": t["f1_macro"], "high_risk_auc": t["high_risk"]["roc_auc"],
                        "active": v == service.version})
        return out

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
                spec = ref["numeric"][f]
                entry.update(type="number", typical=spec["median"], min=spec["min"], max=spec["max"])
            else:
                entry.update(type="category", typical=ref["categorical"][f]["mode"],
                             options=sorted(k for k in ref["categorical"][f]["expected"] if k != "__missing__"))
            fields.append(entry)
        imp = m["global_importance"]
        for e in fields:
            e["importance"] = imp.get(e["name"], 0)
        fields.sort(key=lambda e: -e["importance"])
        return {"fields": fields, "examples": m.get("examples", {})}

    # ------------------------------------------------------------------ scoring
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
        _record(request, [applicant], [result], "api")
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
        _record(request, applicants, results, "batch")
        return {"request_id": request.state.request_id, "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "count": len(results), "results": results}

    @app.post("/v1/score/upload", tags=["scoring"], dependencies=[Depends(require_api_key)])
    async def score_upload(
        request: Request,
        file: UploadFile = File(..., description="Applicants (.csv/.xlsx/.parquet), or the bureau file if `internal` is given"),
        internal: UploadFile | None = File(None, description="Optional internal trade-line file, joined on id_column"),
        id_column: str = Query("PROSPECTID"),
    ):
        start = time.perf_counter()
        blobs = []
        for up in [file] + ([internal] if internal is not None else []):
            data = await up.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{up.filename} exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
            blobs.append((up.filename, data))
        frames = await run_in_threadpool(lambda: [_read_upload(n, d) for n, d in blobs])
        frame = frames[0]
        if len(frames) == 2:
            if id_column not in frames[0] or id_column not in frames[1]:
                raise HTTPException(422, f"Both files need the id column {id_column!r} to be joined")
            frame = frames[1].merge(frames[0], on=id_column, how="inner")
        if frame.empty:
            raise HTTPException(422, "No rows to score")
        if len(frame) > MAX_UPLOAD_ROWS:
            raise HTTPException(413, f"{len(frame)} rows; the interactive limit is {MAX_UPLOAD_ROWS}. "
                                     "Use the batch CLI for larger files.")
        missing_all = [f for f in service.input_features if f not in frame.columns]
        with m_latency.labels("upload").time():
            results = await run_in_threadpool(service.score, frame, explain=True)
        ids = frame[id_column].astype(str).tolist() if id_column in frame else [None] * len(frame)
        for i, r in zip(ids, results):
            r["applicant_id"] = i
        applicants = frame.to_dict(orient="records")
        _record(request, applicants, results, "upload")
        m_requests.labels("upload", "ok").inc()
        counts = pd.Series([r["decision"] for r in results]).value_counts().to_dict()
        return {
            "request_id": request.state.request_id,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "count": len(results),
            "summary": {"by_decision": counts,
                        "by_tier": pd.Series([r["risk_tier"] for r in results]).value_counts().to_dict()},
            "missing_columns": missing_all,
            "results": [{**{k: v for k, v in r.items() if k != "explanation"},
                         "summary": r["explanation"]["summary"],
                         "top_reasons": [x["label"] for x in r["explanation"]["reasons"][:3]]} for r in results],
        }

    # ------------------------------------------------------------------ history & monitoring
    @app.get("/v1/decisions", tags=["history"], dependencies=[Depends(require_api_key)])
    def decisions(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                  decision: str | None = None, tier: str | None = None, q: str | None = Query(None, max_length=64)):
        if decision and decision not in DECISIONS:
            raise HTTPException(422, f"decision must be one of {sorted(DECISIONS)}")
        if tier and tier not in cfg.decision.classes:
            raise HTTPException(422, f"tier must be one of {cfg.decision.classes}")
        return store.query(limit=limit, offset=offset, decision=decision, tier=tier, q=q)

    @app.get("/v1/decisions/{decision_id}", tags=["history"], dependencies=[Depends(require_api_key)])
    def decision_detail(decision_id: int):
        row = store.get(decision_id)
        if row is None:
            raise HTTPException(404, "Decision not found")
        return row

    @app.get("/v1/stats", tags=["history"], dependencies=[Depends(require_api_key)])
    def stats():
        return {**store.stats(), "model_version": service.version}

    @app.get("/v1/monitoring/drift", tags=["monitoring"], dependencies=[Depends(require_api_key)])
    def drift(last_n: int = Query(5000, ge=1, le=100_000)):
        rows = store.recent_inputs(last_n, service.version)
        if len(rows) < 50:
            return {"status": "insufficient_data", "rows": len(rows), "min_rows": 50}
        frame = pd.DataFrame([r["inputs"] for r in rows])
        cleaned = service.pipeline.named_steps["clean"].transform(frame)
        mon = cfg.monitoring
        return {
            "status": "ok",
            "model_version": service.version,
            "thresholds": {"warn": mon.psi_warn, "alert": mon.psi_alert},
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

    # ------------------------------------------------------------------ frontend
    dist = Path(os.environ.get("FRONTEND_DIST", PROJECT_ROOT / "frontend" / "dist"))
    if (dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith(("v1/", "health/")):
                raise HTTPException(404)
            candidate = (dist / path).resolve()
            if path and candidate.is_file() and dist.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")  # client-side routes
    else:
        @app.get("/", include_in_schema=False)
        def ui():
            return FileResponse(STATIC / "index.html")

    return app


def _jsonable(v):
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v != v:
        return None
    return v


def __getattr__(name: str):
    # Lazily build the module-level `app` so importing this module (e.g. in tests) has no side effects.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
