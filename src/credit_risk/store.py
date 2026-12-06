"""Durable decision store (SQLite, WAL mode).

Every scored applicant is recorded with its inputs, outcome and top reasons.
This backs the decision history, portfolio statistics and drift monitoring.
SQLite suits one host; point the same interface at Postgres for a multi-host deployment.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                    TEXT    NOT NULL,
    request_id            TEXT    NOT NULL,
    channel               TEXT    NOT NULL,
    model_version         TEXT    NOT NULL,
    applicant_id          TEXT,
    risk_tier             TEXT    NOT NULL,
    risk_label            TEXT    NOT NULL,
    decision              TEXT    NOT NULL,
    high_risk_probability REAL    NOT NULL,
    risk_index            REAL    NOT NULL,
    summary               TEXT,
    reasons               TEXT,
    warnings              TEXT,
    inputs                TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_decisions_ts       ON decisions (ts);
CREATE INDEX IF NOT EXISTS ix_decisions_decision ON decisions (decision);
CREATE INDEX IF NOT EXISTS ix_decisions_tier     ON decisions (risk_tier);
CREATE INDEX IF NOT EXISTS ix_decisions_version  ON decisions (model_version);
"""

COLUMNS = ["ts", "request_id", "channel", "model_version", "applicant_id", "risk_tier", "risk_label", "decision",
           "high_risk_probability", "risk_index", "summary", "reasons", "warnings", "inputs"]
JSON_COLUMNS = {"reasons", "warnings", "inputs"}


class DecisionStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _row(r: sqlite3.Row, with_inputs: bool = True) -> dict:
        out = dict(r)
        for k in JSON_COLUMNS:
            if k in out and out[k] is not None:
                out[k] = json.loads(out[k])
        if not with_inputs:
            out.pop("inputs", None)
        return out

    def insert_many(self, rows: list[dict]) -> None:
        if not rows:
            return
        values = [
            tuple(json.dumps(r.get(c), default=str) if c in JSON_COLUMNS else r.get(c) for c in COLUMNS)
            for r in rows
        ]
        placeholders = ",".join("?" * len(COLUMNS))
        with self._write_lock, self._conn() as c:
            c.executemany(f"INSERT INTO decisions ({','.join(COLUMNS)}) VALUES ({placeholders})", values)

    def _where(self, decision: str | None, tier: str | None, q: str | None, model_version: str | None):
        clauses, params = [], []
        if decision:
            clauses.append("decision = ?")
            params.append(decision)
        if tier:
            clauses.append("risk_tier = ?")
            params.append(tier)
        if q:
            clauses.append("(applicant_id LIKE ? OR request_id LIKE ?)")
            params += [f"%{q}%", f"%{q}%"]
        if model_version:
            clauses.append("model_version = ?")
            params.append(model_version)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def query(self, limit: int = 50, offset: int = 0, decision: str | None = None, tier: str | None = None,
              q: str | None = None) -> dict:
        where, params = self._where(decision, tier, q, None)
        with self._conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM decisions{where}", params).fetchone()[0]
            rows = c.execute(
                f"SELECT * FROM decisions{where} ORDER BY id DESC LIMIT ? OFFSET ?", [*params, limit, offset]
            ).fetchall()
        return {"total": total, "items": [self._row(r, with_inputs=False) for r in rows]}

    def get(self, decision_id: int) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,)).fetchone()
        return self._row(r) if r else None

    def stats(self) -> dict:
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
            by_decision = dict(c.execute("SELECT decision, COUNT(*) FROM decisions GROUP BY decision").fetchall())
            by_tier = dict(c.execute("SELECT risk_tier, COUNT(*) FROM decisions GROUP BY risk_tier").fetchall())
            by_channel = dict(c.execute("SELECT channel, COUNT(*) FROM decisions GROUP BY channel").fetchall())
            avg = c.execute("SELECT AVG(high_risk_probability) FROM decisions").fetchone()[0]
            flagged = c.execute("SELECT COUNT(*) FROM decisions WHERE warnings != '[]'").fetchone()[0]
            daily = c.execute(
                "SELECT substr(ts, 1, 10) AS day, decision, COUNT(*) FROM decisions "
                "GROUP BY day, decision ORDER BY day DESC LIMIT 400"
            ).fetchall()
            reasons = c.execute(
                "SELECT reasons FROM decisions WHERE decision != 'APPROVE' ORDER BY id DESC LIMIT 5000"
            ).fetchall()
        top_reasons: dict[str, int] = {}
        for (blob,) in reasons:
            for item in json.loads(blob or "[]")[:3]:
                label = item["label"] if isinstance(item, dict) else str(item)
                top_reasons[label] = top_reasons.get(label, 0) + 1
        days: dict[str, dict[str, int]] = {}
        for day, decision, n in daily:
            days.setdefault(day, {})[decision] = n
        return {
            "total": total,
            "by_decision": by_decision,
            "by_tier": by_tier,
            "by_channel": by_channel,
            "avg_high_risk_probability": round(avg, 4) if avg is not None else None,
            "with_data_quality_warnings": flagged,
            "daily": [{"day": d, **v} for d, v in sorted(days.items())],
            "top_adverse_reasons": sorted(top_reasons.items(), key=lambda kv: -kv[1])[:10],
        }

    def recent_inputs(self, n: int, model_version: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT inputs, risk_tier FROM decisions WHERE model_version = ? ORDER BY id DESC LIMIT ?",
                (model_version, n),
            ).fetchall()
        return [{"inputs": json.loads(r["inputs"]), "risk_tier": r["risk_tier"]} for r in rows]
