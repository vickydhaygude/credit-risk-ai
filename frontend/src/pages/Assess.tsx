import { useMemo, useState, type FormEvent } from "react";
import { ContributionChart } from "../components/ContributionChart";
import { IconWarn } from "../components/icons";
import { Card, DecisionBadge, ErrorBox, PageHead, Skeleton, Tile } from "../components/ui";
import { api, type ModelReport, type ScoreResult, type SchemaField } from "../lib/api";
import { pct, TIER_LABELS } from "../lib/format";
import { useAsync } from "../lib/useAsync";

const PRIMARY_FIELDS = 10;
type FormState = Record<string, string>;

function toForm(example: Record<string, unknown>): FormState {
  const out: FormState = {};
  for (const [k, v] of Object.entries(example)) out[k] = v === null || v === undefined ? "" : String(v);
  return out;
}

export default function Assess() {
  const meta = useAsync(async () => {
    const [schema, report, model] = await Promise.all([api.schema(), api.report(), api.model()]);
    return { schema, report, model };
  });
  const [form, setForm] = useState<FormState>({});
  const [applicantId, setApplicantId] = useState("");
  const [narrative, setNarrative] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [result, setResult] = useState<{ result: ScoreResult; latency_ms: number; request_id: string } | null>(null);

  const fields = meta.data?.schema.fields ?? [];
  const [primary, secondary] = useMemo(() => [fields.slice(0, PRIMARY_FIELDS), fields.slice(PRIMARY_FIELDS)], [fields]);
  const filled = Object.values(form).filter((v) => v !== "").length;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const applicant: Record<string, unknown> = {};
    for (const f of fields) {
      const raw = form[f.name];
      if (raw === undefined || raw === "") continue;
      applicant[f.name] = f.type === "number" ? Number(raw) : raw;
    }
    if (applicantId.trim()) applicant.applicant_id = applicantId.trim();
    setBusy(true);
    setError(null);
    try {
      setResult(await api.score(applicant, narrative));
    } catch (err) {
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="page">
      <PageHead title="New assessment" description="Enter what is known from the credit file. Blank fields are treated as not available and imputed; too many blanks route the application to manual review." />
      {meta.error && <ErrorBox error={meta.error} onRetry={meta.reload} />}
      <div className="assess">
        <Card title="Applicant" subtitle={meta.data ? `${filled} of ${fields.length} inputs provided · ordered by influence on the model` : undefined}>
          {!meta.data ? <Skeleton height={300} /> : (
            <form onSubmit={submit} noValidate>
              <div className="toolbar" style={{ marginBottom: 14 }}>
                <span className="small muted">Load a sample:</span>
                {Object.keys(meta.data.schema.examples).map((k) => (
                  <button type="button" key={k} className="btn btn-sm" onClick={() => { setForm(toForm(meta.data!.schema.examples[k])); setApplicantId(`SAMPLE-${k}`); }}>
                    {k} · {TIER_LABELS[k]}
                  </button>
                ))}
                <button type="button" className="btn btn-sm btn-ghost" onClick={() => { setForm({}); setApplicantId(""); setResult(null); }}>Clear</button>
              </div>
              <label className="field" style={{ marginBottom: 12 }}>
                <span>Applicant reference</span>
                <input value={applicantId} maxLength={64} placeholder="e.g. APP-2026-00123" onChange={(e) => setApplicantId(e.target.value)} />
              </label>
              <div className="form-grid">
                {primary.map((f) => <FieldInput key={f.name} field={f} value={form[f.name] ?? ""} onChange={(v) => setForm({ ...form, [f.name]: v })} />)}
              </div>
              <details className="more">
                <summary>More inputs ({secondary.length})</summary>
                <div className="form-grid">
                  {secondary.map((f) => <FieldInput key={f.name} field={f} value={form[f.name] ?? ""} onChange={(v) => setForm({ ...form, [f.name]: v })} />)}
                </div>
              </details>
              <label style={{ display: "flex", gap: 8, alignItems: "center", margin: "14px 0 4px" }}>
                <input type="checkbox" style={{ width: "auto" }} checked={narrative} onChange={(e) => setNarrative(e.target.checked)} />
                <span>Write a customer-facing explanation{meta.data.model.narrative_llm_available ? " (Claude)" : ""}</span>
              </label>
              <button className="btn btn-primary btn-block" disabled={busy} style={{ marginTop: 10 }}>
                {busy ? "Assessing…" : "Assess applicant"}
              </button>
            </form>
          )}
        </Card>

        <div className="grid" style={{ alignContent: "start" }}>
          {error && <ErrorBox error={error} />}
          {!result && !error && (
            <div className="card empty">
              <h2>No assessment yet</h2>
              <p>Load a sample applicant or enter details, then choose <b>Assess applicant</b>.</p>
            </div>
          )}
          {result && meta.data && <ResultView res={result} report={meta.data.report} />}
        </div>
      </div>
    </main>
  );
}

function FieldInput({ field, value, onChange }: { field: SchemaField; value: string; onChange: (v: string) => void }) {
  const invalid = field.type === "number" && value !== "" && (Number.isNaN(Number(value)) || (Number(value) < 0 && Number(value) !== -99999));
  const typical = field.typical === null || field.typical === undefined ? null : String(field.typical);
  return (
    <label className="field" title={field.description}>
      <span>{field.label}</span>
      {field.type === "category" ? (
        <select value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="">Not available</option>
          {(field.options ?? []).map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      ) : (
        <input type="number" inputMode="decimal" step="any" min={0} value={value} aria-invalid={invalid}
          placeholder={typical ?? ""} onChange={(e) => onChange(e.target.value)} />
      )}
      <small>{typical !== null ? `Typical: ${typical}` : field.name}</small>
    </label>
  );
}

function ResultView({ res, report }: { res: { result: ScoreResult; latency_ms: number; request_id: string }; report: ModelReport }) {
  const r = res.result;
  const ex = r.explanation!;
  const policy = report.decision_policy;
  const highRisk = report.high_risk_classes.includes(r.risk_tier);
  return (
    <>
      <Card>
        <div className="verdict">
          <DecisionBadge decision={r.decision} large />
          <span className="tier">{r.risk_label} <span className="muted" style={{ fontWeight: 500 }}>({r.risk_tier})</span></span>
          <span className="muted small" style={{ marginLeft: "auto" }}>{highRisk ? "Likely to default" : "Unlikely to default"}</span>
        </div>
        <p style={{ margin: "12px 0 16px", color: "var(--text-2)" }}>{ex.summary}</p>
        {r.data_quality_warnings.length > 0 && (
          <div className="alert warn" style={{ marginBottom: 16 }}>
            <IconWarn aria-hidden />
            <div>{r.data_quality_warnings.map((w) => <div key={w}>{w}</div>)}</div>
          </div>
        )}
        <h3 style={{ marginBottom: 10 }}>Probability of high risk (P3 or P4)</h3>
        <div className="meter" style={{ ["--a" as string]: `${policy.approve_max_high_risk_prob * 100}%`, ["--d" as string]: `${policy.decline_min_high_risk_prob * 100}%` }}
          role="img" aria-label={`Probability of high risk ${pct(r.high_risk_probability)}`}>
          <div className="meter-marker" style={{ left: `${r.high_risk_probability * 100}%` }} />
        </div>
        <div className="meter-scale">
          <span>0%</span>
          <span>Approve below {pct(policy.approve_max_high_risk_prob, 0)}</span>
          <span>Decline from {pct(policy.decline_min_high_risk_prob, 0)}</span>
          <span>100%</span>
        </div>
      </Card>

      <div className="grid grid-3">
        <Tile label="P(high risk)" value={pct(r.high_risk_probability)} />
        <Tile label="Risk index" value={r.risk_index.toFixed(0)} sub="0 best · 100 worst" />
        <Tile label="Scoring time" value={`${res.latency_ms.toFixed(0)} ms`} sub="including explanation" />
      </div>

      <Card title="Tier probabilities">
        <div className="pbars">
          {Object.entries(r.probabilities).map(([k, v]) => (
            <div key={k} className={`pbar${k === r.risk_tier ? " on" : ""}`}>
              <span>{k} · {TIER_LABELS[k]}</span>
              <div className="track"><div className="fill" style={{ width: `${v * 100}%` }} /></div>
              <span className="num" style={{ textAlign: "right" }}>{pct(v)}</span>
            </div>
          ))}
        </div>
      </Card>

      <Card title="What drove this assessment" subtitle="The strongest factors in either direction for this applicant">
        <ContributionChart reasons={ex.reasons} mitigating={ex.mitigating_factors} predictedHighRisk={highRisk} />
      </Card>

      {r.narrative && (
        <Card title="Customer explanation" subtitle={r.narrative.source === "template" ? "Generated from the reason codes" : `Written by ${r.narrative.source.replace("llm:", "")} from the reason codes only`}>
          <div className="narrative">{r.narrative.text}</div>
        </Card>
      )}

      <div className="grid grid-2">
        <Card title={`Reasons for "${r.risk_label}"`}>
          <ul className={`reasons${highRisk ? "" : " down"}`}>
            {ex.reasons.map((x) => <li key={x.label}><div className="t">{x.label}: {x.display_value}</div><div className="d">Typical applicant: {x.typical_value}</div></li>)}
          </ul>
        </Card>
        <Card title="Factors pointing the other way">
          {ex.mitigating_factors.length ? (
            <ul className={`reasons${highRisk ? " down" : ""}`}>
              {ex.mitigating_factors.map((x) => <li key={x.label}><div className="t">{x.label}: {x.display_value}</div><div className="d">Typical applicant: {x.typical_value}</div></li>)}
            </ul>
          ) : <p className="muted">None of note.</p>}
        </Card>
      </div>
      <p className="small muted">Request <code>{res.request_id}</code> · model <code>{r.model_version}</code></p>
    </>
  );
}
