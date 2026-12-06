import { Fragment, useEffect, useState } from "react";
import { IconClose, IconWarn } from "../components/icons";
import { Card, DecisionBadge, ErrorBox, PageHead, Skeleton, TierChip } from "../components/ui";
import { api, type DecisionRow } from "../lib/api";
import { dateTime, num, pct } from "../lib/format";
import { useAsync } from "../lib/useAsync";

const PAGE = 25;

export default function Decisions() {
  const [decision, setDecision] = useState("");
  const [tier, setTier] = useState("");
  const [q, setQ] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const [openId, setOpenId] = useState<number | null>(null);

  useEffect(() => {
    const t = window.setTimeout(() => { setQuery(q); setPage(0); }, 300);
    return () => window.clearTimeout(t);
  }, [q]);

  const list = useAsync(() => api.decisions({ limit: PAGE, offset: page * PAGE, decision, tier, q: query }), [decision, tier, query, page]);

  return (
    <main className="page">
      <PageHead title="Decisions" description="Audit trail of every assessment: outcome, model version, reasons and the inputs used." />
      <Card
        actions={
          <div className="toolbar">
            <input type="search" placeholder="Search applicant or request id" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search" />
            <select value={decision} onChange={(e) => { setDecision(e.target.value); setPage(0); }} aria-label="Decision">
              <option value="">All decisions</option>
              <option value="APPROVE">Approve</option>
              <option value="MANUAL_REVIEW">Manual review</option>
              <option value="DECLINE">Decline</option>
            </select>
            <select value={tier} onChange={(e) => { setTier(e.target.value); setPage(0); }} aria-label="Tier">
              <option value="">All tiers</option>
              {["P1", "P2", "P3", "P4"].map((t) => <option key={t} value={t}>{t}</option>)}
            </select>
          </div>
        }
        title={list.data ? `${num(list.data.total)} decisions` : "Decisions"}
      >
        {list.error && <ErrorBox error={list.error} onRetry={list.reload} />}
        {list.loading && !list.data && <Skeleton height={240} />}
        {list.data && list.data.items.length === 0 && <div className="empty">No decisions match these filters.</div>}
        {list.data && list.data.items.length > 0 && (
          <>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Time</th><th>Applicant</th><th>Channel</th><th>Decision</th><th>Tier</th><th className="r">P(high risk)</th><th>Main reasons</th></tr></thead>
                <tbody>
                  {list.data.items.map((d) => (
                    <tr key={d.id} className="clickable" tabIndex={0} onClick={() => setOpenId(d.id)} onKeyDown={(e) => e.key === "Enter" && setOpenId(d.id)}>
                      <td className="nowrap muted">{dateTime(d.ts)}</td>
                      <td className="mono">{d.applicant_id ?? "—"}</td>
                      <td><span className="pill">{d.channel}</span></td>
                      <td><DecisionBadge decision={d.decision} /></td>
                      <td><TierChip tier={d.risk_tier} /></td>
                      <td className="r">{pct(d.high_risk_probability)}</td>
                      <td>{d.reasons.slice(0, 2).map((r) => r.label).join(" · ") || "—"}{d.warnings.length > 0 && <span className="pill" style={{ marginLeft: 6 }} title={d.warnings.join("\n")}>⚠ {d.warnings.length}</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pager">
              <span className="small muted">Page {page + 1} of {Math.max(1, Math.ceil(list.data.total / PAGE))}</span>
              <div className="toolbar">
                <button className="btn btn-sm" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
                <button className="btn btn-sm" disabled={(page + 1) * PAGE >= list.data.total} onClick={() => setPage(page + 1)}>Next</button>
              </div>
            </div>
          </>
        )}
      </Card>
      {openId !== null && <DecisionDrawer id={openId} onClose={() => setOpenId(null)} />}
    </main>
  );
}

function DecisionDrawer({ id, onClose }: { id: number; onClose: () => void }) {
  const { data, error } = useAsync(() => api.decision(id), [id]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-modal="true" aria-label="Decision detail">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2>Decision #{id}</h2>
          <button className="btn btn-ghost btn-sm" onClick={onClose} aria-label="Close"><IconClose /></button>
        </div>
        {error && <ErrorBox error={error} />}
        {!data ? <Skeleton height={200} /> : <Detail d={data} />}
      </aside>
    </>
  );
}

function Detail({ d }: { d: DecisionRow }) {
  return (
    <>
      <div className="verdict"><DecisionBadge decision={d.decision} large /><TierChip tier={d.risk_tier} /></div>
      {d.summary && <p style={{ margin: 0, color: "var(--text-2)" }}>{d.summary}</p>}
      <dl className="kv">
        <dt>Applicant</dt><dd className="mono">{d.applicant_id ?? "—"}</dd>
        <dt>Probability of high risk</dt><dd>{pct(d.high_risk_probability)}</dd>
        <dt>Risk index</dt><dd>{d.risk_index.toFixed(0)}</dd>
        <dt>Time</dt><dd>{dateTime(d.ts)}</dd>
        <dt>Channel</dt><dd>{d.channel}</dd>
        <dt>Model version</dt><dd className="mono">{d.model_version}</dd>
        <dt>Request id</dt><dd className="mono">{d.request_id.slice(0, 16)}</dd>
      </dl>
      {d.warnings.length > 0 && <div className="alert warn"><IconWarn aria-hidden /><div>{d.warnings.map((w) => <div key={w}>{w}</div>)}</div></div>}
      <div>
        <h3 style={{ marginBottom: 8 }}>Reasons</h3>
        <ul className="reasons">
          {d.reasons.map((r) => <li key={r.label}><div className="t">{r.label}: {r.display_value}</div><div className="d">Typical applicant: {r.typical_value}</div></li>)}
        </ul>
      </div>
      {d.inputs && (
        <details>
          <summary style={{ cursor: "pointer", color: "var(--accent)", fontWeight: 560 }}>Inputs used ({Object.keys(d.inputs).length})</summary>
          <dl className="kv" style={{ marginTop: 10 }}>
            {Object.entries(d.inputs).map(([k, v]) => (
              <Fragment key={k}><dt className="mono">{k}</dt><dd>{v === null ? <span className="muted">missing</span> : String(v)}</dd></Fragment>
            ))}
          </dl>
        </details>
      )}
    </>
  );
}
