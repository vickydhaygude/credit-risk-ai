import { useRef, useState, type DragEvent } from "react";
import { IconDownload, IconUpload, IconWarn } from "../components/icons";
import { Card, DecisionBadge, DecisionShare, ErrorBox, PageHead, Tile, TierChip } from "../components/ui";
import { api, type Decision, type UploadResponse } from "../lib/api";
import { num, pct } from "../lib/format";

const PAGE = 50;

function FilePicker({ label, hint, file, onFile }: { label: string; hint: string; file: File | null; onFile: (f: File | null) => void }) {
  const ref = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
  };
  return (
    <div
      className={`drop${over ? " over" : ""}`}
      role="button"
      tabIndex={0}
      onClick={() => ref.current?.click()}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && ref.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
    >
      <input ref={ref} type="file" hidden accept=".csv,.xlsx,.xls,.parquet" onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
      <strong>{label}</strong>
      {file ? <span className="mono">{file.name} · {(file.size / 1024 / 1024).toFixed(1)} MB</span> : <span className="muted small">{hint}</span>}
      {file && <div><button type="button" className="btn btn-sm btn-ghost" onClick={(e) => { e.stopPropagation(); onFile(null); }}>Remove</button></div>}
    </div>
  );
}

function toCsv(rows: UploadResponse["results"]): string {
  const cols = ["applicant_id", "decision", "risk_tier", "risk_label", "high_risk_probability", "risk_index", "reason_1", "reason_2", "reason_3", "data_quality_warnings", "model_version"];
  const esc = (v: unknown) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = rows.map((r) => [r.applicant_id, r.decision, r.risk_tier, r.risk_label, r.high_risk_probability, r.risk_index,
    r.top_reasons[0], r.top_reasons[1], r.top_reasons[2], r.data_quality_warnings.join(" | "), r.model_version].map(esc).join(","));
  return [cols.join(","), ...lines].join("\n");
}

export default function Batch() {
  const [file, setFile] = useState<File | null>(null);
  const [internal, setInternal] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [res, setRes] = useState<UploadResponse | null>(null);
  const [filter, setFilter] = useState<Decision | "">("");
  const [page, setPage] = useState(0);

  const run = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    setRes(null);
    try {
      setRes(await api.upload(file, internal));
      setPage(0);
      setFilter("");
    } catch (e) {
      setError(e instanceof Error ? e : new Error(String(e)));
    } finally {
      setBusy(false);
    }
  };

  const rows = res ? res.results.filter((r) => !filter || r.decision === filter) : [];
  const download = () => {
    if (!res) return;
    const url = URL.createObjectURL(new Blob([toCsv(res.results)], { type: "text/csv" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: `scored_${res.request_id.slice(0, 8)}.csv` });
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <main className="page">
      <PageHead title="Batch scoring" description="Score a file of applicants (up to 10,000 rows). Every row gets a decision, tier and its top reasons; results are recorded in the decision history." />
      <Card title="Upload">
        <div className="grid grid-2">
          <FilePicker label="Applicants file" hint="CSV, Excel or Parquet: one row per applicant, or the bureau file" file={file} onFile={setFile} />
          <FilePicker label="Internal trade-line file (optional)" hint="Joined to the applicants file on PROSPECTID" file={internal} onFile={setInternal} />
        </div>
        <div className="toolbar" style={{ marginTop: 14 }}>
          <button className="btn btn-primary" disabled={!file || busy} onClick={run}><IconUpload aria-hidden />{busy ? "Scoring…" : "Score file"}</button>
          <span className="small muted">Columns are matched by name; extra columns are ignored.</span>
        </div>
      </Card>
      {error && <ErrorBox error={error} />}
      {res && (
        <>
          <div className="grid grid-4">
            <Tile label="Applicants scored" value={num(res.count)} sub={`in ${(res.latency_ms / 1000).toFixed(1)} s`} />
            <Tile label="Approve" value={pct((res.summary.by_decision.APPROVE ?? 0) / res.count)} sub={`${num(res.summary.by_decision.APPROVE ?? 0)} applicants`} />
            <Tile label="Manual review" value={pct((res.summary.by_decision.MANUAL_REVIEW ?? 0) / res.count)} sub={`${num(res.summary.by_decision.MANUAL_REVIEW ?? 0)} applicants`} />
            <Tile label="Decline" value={pct((res.summary.by_decision.DECLINE ?? 0) / res.count)} sub={`${num(res.summary.by_decision.DECLINE ?? 0)} applicants`} />
          </div>
          {res.missing_columns.length > 0 && (
            <div className="alert warn"><IconWarn aria-hidden /><div>
              {res.missing_columns.length} model inputs were not in the file and were treated as missing: <span className="mono">{res.missing_columns.slice(0, 12).join(", ")}{res.missing_columns.length > 12 ? "…" : ""}</span>.
              {" "}If this is the bureau file alone, add the internal trade-line file.
            </div></div>
          )}
          <Card title="Decision mix"><DecisionShare counts={res.summary.by_decision} /></Card>
          <Card
            title="Results"
            actions={
              <div className="toolbar">
                <select value={filter} onChange={(e) => { setFilter(e.target.value as Decision | ""); setPage(0); }} aria-label="Filter by decision">
                  <option value="">All decisions</option>
                  <option value="APPROVE">Approve</option>
                  <option value="MANUAL_REVIEW">Manual review</option>
                  <option value="DECLINE">Decline</option>
                </select>
                <button className="btn" onClick={download}><IconDownload aria-hidden />Download CSV</button>
              </div>
            }
          >
            <div className="table-wrap">
              <table>
                <thead><tr><th>Applicant</th><th>Decision</th><th>Tier</th><th className="r">P(high risk)</th><th>Top reasons</th><th>Flags</th></tr></thead>
                <tbody>
                  {rows.slice(page * PAGE, (page + 1) * PAGE).map((r, i) => (
                    <tr key={`${r.applicant_id}-${i}`}>
                      <td className="mono">{r.applicant_id ?? "—"}</td>
                      <td><DecisionBadge decision={r.decision} /></td>
                      <td><TierChip tier={r.risk_tier} /></td>
                      <td className="r">{pct(r.high_risk_probability)}</td>
                      <td>{r.top_reasons.join(" · ")}</td>
                      <td>{r.data_quality_warnings.length ? <span className="pill" title={r.data_quality_warnings.join("\n")}>{r.data_quality_warnings.length}</span> : ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pager">
              <span className="small muted">{num(rows.length)} rows · page {page + 1} of {Math.max(1, Math.ceil(rows.length / PAGE))}</span>
              <div className="toolbar">
                <button className="btn btn-sm" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
                <button className="btn btn-sm" disabled={(page + 1) * PAGE >= rows.length} onClick={() => setPage(page + 1)}>Next</button>
              </div>
            </div>
          </Card>
        </>
      )}
    </main>
  );
}
