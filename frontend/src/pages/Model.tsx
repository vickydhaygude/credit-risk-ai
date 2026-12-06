import { RankedBars } from "../components/charts";
import { Card, ErrorBox, LoadingGrid, PageHead, Tile } from "../components/ui";
import { api, type ModelReport } from "../lib/api";
import { dateTime, dec, num, pct, modelName, TIER_LABELS } from "../lib/format";
import { useAsync } from "../lib/useAsync";

export default function ModelPage() {
  const { data, error, loading, reload } = useAsync(async () => {
    const [report, versions] = await Promise.all([api.report(), api.versions()]);
    return { report, versions };
  });
  return (
    <main className="page">
      <PageHead title="Model" description="How the serving model was built and how it performs on applicants it never saw during training." />
      {error && <ErrorBox error={error} onRetry={reload} />}
      {loading && !data && <LoadingGrid tiles={5} />}
      {data && <Body report={data.report} versions={data.versions} />}
    </main>
  );
}

function Body({ report, versions }: { report: ModelReport; versions: Awaited<ReturnType<typeof api.versions>> }) {
  const t = report.test_results[report.champion];
  const sel = report.selection_report;
  return (
    <>
      <Card>
        <div style={{ display: "flex", gap: 24, flexWrap: "wrap", alignItems: "baseline" }}>
          <div><div className="small muted">Champion</div><div style={{ fontSize: 18, fontWeight: 650 }}>{modelName(report.champion)}</div></div>
          <div><div className="small muted">Version</div><code>{report.version}</code></div>
          <div><div className="small muted">Trained</div>{dateTime(report.trained_at)} <span className="muted small">({report.training_seconds}s)</span></div>
          <div><div className="small muted">Selected by</div>{report.config.training.cv_folds}-fold CV · {report.config.training.selection_metric}</div>
          <div><div className="small muted">Data</div>{num(report.data.rows_train)} train · {num(report.data.rows_test)} hold-out</div>
        </div>
      </Card>

      <div className="grid grid-5">
        <Tile label="Accuracy" value={pct(t.accuracy)} sub="4-tier, hold-out" />
        <Tile label="F1 (macro)" value={dec(t.f1_macro)} sub="Average over tiers" />
        <Tile label="AUC · high risk" value={dec(t.high_risk.roc_auc)} sub="P3/P4 vs P1/P2" />
        <Tile label="Gini" value={dec(t.high_risk.gini)} sub="2 × AUC − 1" />
        <Tile label="KS" value={dec(t.high_risk.ks)} sub="Max separation" />
      </div>

      <Card title="Model comparison" subtitle="The champion is chosen on cross-validation; hold-out figures are reported, never used to choose.">
        <div className="table-wrap">
          <table>
            <thead><tr><th>Model</th><th className="r">CV F1 (macro)</th><th className="r">CV log-loss</th><th className="r">Test accuracy</th><th className="r">Test F1</th><th className="r">AUC</th><th className="r">Gini</th><th className="r">KS</th></tr></thead>
            <tbody>
              {Object.entries(report.cv_results).map(([name, cv]) => {
                const m = report.test_results[name];
                return (
                  <tr key={name} className={name === report.champion ? "highlight" : ""}>
                    <td><b>{modelName(name)}</b>{name === report.champion && <span className="pill" style={{ marginLeft: 8 }}>champion</span>}</td>
                    <td className="r">{dec(cv.f1_macro.mean)} <span className="muted">± {dec(cv.f1_macro.std)}</span></td>
                    <td className="r">{dec(cv.log_loss.mean)}</td>
                    <td className="r">{pct(m.accuracy)}</td>
                    <td className="r">{dec(m.f1_macro)}</td>
                    <td className="r">{dec(m.high_risk.roc_auc)}</td>
                    <td className="r">{dec(m.high_risk.gini)}</td>
                    <td className="r">{dec(m.high_risk.ks)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid grid-2">
        <Card title="Confusion matrix" subtitle="Hold-out applicants; shading is the share of each actual tier">
          <Confusion classes={report.classes} matrix={t.confusion_matrix} />
        </Card>
        <Card title="Per-tier performance">
          <div className="table-wrap">
            <table>
              <thead><tr><th>Tier</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">F1</th><th className="r">Support</th></tr></thead>
              <tbody>
                {Object.entries(t.per_class).map(([c, m]) => (
                  <tr key={c}><td>{c} · {TIER_LABELS[c]}</td><td className="r">{dec(m.precision)}</td><td className="r">{dec(m.recall)}</td><td className="r">{dec(m.f1)}</td><td className="r">{num(m.support)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small muted" style={{ marginBottom: 0 }}>P3 sits between P2 and P4 and is the hardest tier; borderline cases are routed to manual review by the decision policy.</p>
        </Card>
      </div>

      <Card title="What the model relies on" subtitle="Share of total attribution (mean |SHAP|) across hold-out applicants">
        <RankedBars
          data={report.global_importance.slice(0, 12).map((g) => ({ name: g.label, value: g.share, detail: g.feature }))}
          format={(v) => pct(v, 1)}
          valueLabel="Share of attribution"
        />
      </Card>

      <div className="grid grid-2">
        <Card title="Feature selection" subtitle="Fitted on the training split only">
          <dl className="kv">
            <dt>Excluded by policy</dt><dd>{[...sel.excluded, ...(report.config.features.include_credit_score ? [] : ["Credit_Score (leakage)"])].join(", ")}</dd>
            <dt>Dropped: &gt;20% missing</dt><dd>{Object.keys(sel.dropped_missing).length}</dd>
            <dt>Dropped: VIF &gt; 6 (multicollinearity)</dt><dd>{sel.vif_dropped.length}</dd>
            <dt>Numeric kept (ANOVA p ≤ 0.05)</dt><dd>{sel.numeric_selected.length}</dd>
            <dt>Categorical kept (Chi-square)</dt><dd>{sel.categorical_selected.join(", ")}</dd>
          </dl>
        </Card>
        <Card title="Decision policy">
          <dl className="kv">
            <dt>Approve when P(high risk) is below</dt><dd>{pct(report.decision_policy.approve_max_high_risk_prob, 0)}</dd>
            <dt>Decline when P(high risk) is at least</dt><dd>{pct(report.decision_policy.decline_min_high_risk_prob, 0)}</dd>
            <dt>No auto-approval if inputs missing above</dt><dd>{pct(report.decision_policy.max_missing_fraction_for_auto_approve, 0)}</dd>
            <dt>Hold-out approve / review / decline</dt><dd>{pct(report.test_decision_mix.APPROVE)} / {pct(report.test_decision_mix.MANUAL_REVIEW)} / {pct(report.test_decision_mix.DECLINE)}</dd>
          </dl>
        </Card>
      </div>

      <Card title="Model versions">
        <div className="table-wrap">
          <table>
            <thead><tr><th>Version</th><th>Algorithm</th><th>Trained</th><th className="r">F1 (macro)</th><th className="r">AUC</th><th>Status</th></tr></thead>
            <tbody>
              {versions.map((v) => (
                <tr key={v.version}>
                  <td className="mono">{v.version}</td><td>{modelName(v.champion)}</td><td>{dateTime(v.trained_at)}</td>
                  <td className="r">{dec(v.f1_macro)}</td><td className="r">{dec(v.high_risk_auc)}</td>
                  <td>{v.active ? <span className="badge ok">Serving</span> : <span className="pill">Archived</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ marginBottom: 0 }}>Model file SHA-256 <code>{report.model_sha256.slice(0, 16)}…</code> is verified on every load.</p>
      </Card>
    </>
  );
}

function Confusion({ classes, matrix }: { classes: string[]; matrix: number[][] }) {
  const steps = ["--seq-0", "--seq-1", "--seq-2", "--seq-3", "--seq-4", "--seq-5"];
  return (
    <div>
      <div className="heat" style={{ gridTemplateColumns: `72px repeat(${classes.length}, 1fr)` }} role="table" aria-label="Confusion matrix">
        <div className="hdr small">actual ↓ / predicted →</div>
        {classes.map((c) => <div key={c} className="hdr">{c}</div>)}
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return [
            <div key={`h${i}`} className="hdr" style={{ textAlign: "left" }}>{classes[i]}</div>,
            ...row.map((v, j) => {
              const share = v / total;
              const step = Math.min(steps.length - 1, Math.round(share * (steps.length - 1) * 1.15));
              const dark = step >= 3;
              return (
                <div key={`${i}-${j}`} className="cell" title={`Actual ${classes[i]}, predicted ${classes[j]}: ${v} (${pct(share)})`}
                  style={{ background: `var(${steps[step]})`, color: dark ? "#fff" : "var(--text)", fontWeight: i === j ? 650 : 450 }}>
                  {num(v)}<div className="small" style={{ opacity: 0.8 }}>{pct(share, 0)}</div>
                </div>
              );
            }),
          ];
        })}
      </div>
    </div>
  );
}
