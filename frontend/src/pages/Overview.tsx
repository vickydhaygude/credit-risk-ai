import { Link } from "react-router-dom";
import { RankedBars, PairedBars } from "../components/charts";
import { Card, DecisionBadge, DecisionShare, ErrorBox, LoadingGrid, PageHead, Tile, TierChip } from "../components/ui";
import { IconRefresh } from "../components/icons";
import { api } from "../lib/api";
import { dateTime, num, pct, TIER_LABELS } from "../lib/format";
import { useAsync } from "../lib/useAsync";

export default function Overview() {
  const { data, error, loading, reload } = useAsync(async () => {
    const [stats, recent, report] = await Promise.all([api.stats(), api.decisions({ limit: 8 }), api.report()]);
    return { stats, recent, report };
  });

  return (
    <main className="page">
      <PageHead
        title="Portfolio overview"
        description="Every decision issued by the serving model, with the reasons that drove the declines and reviews."
        actions={<button className="btn" onClick={reload}><IconRefresh aria-hidden />Refresh</button>}
      />
      {error && <ErrorBox error={error} onRetry={reload} />}
      {loading && !data && <LoadingGrid />}
      {data && data.stats.total === 0 && (
        <div className="card empty">
          <h2>No decisions yet</h2>
          <p>Score an applicant or upload a file to populate this dashboard.</p>
          <div className="toolbar" style={{ justifyContent: "center" }}>
            <Link className="btn btn-primary" to="/assess">New assessment</Link>
            <Link className="btn" to="/batch">Batch scoring</Link>
          </div>
        </div>
      )}
      {data && data.stats.total > 0 && <Dashboard {...data} />}
    </main>
  );
}

function Dashboard({ stats, recent, report }: {
  stats: Awaited<ReturnType<typeof api.stats>>;
  recent: Awaited<ReturnType<typeof api.decisions>>;
  report: Awaited<ReturnType<typeof api.report>>;
}) {
  const approvals = stats.by_decision.APPROVE ?? 0;
  const tiers = report.classes.map((c) => ({
    name: `${c} · ${TIER_LABELS[c]}`,
    a: (stats.by_tier[c] ?? 0) / stats.total,
    b: report.reference_prediction_distribution[c] ?? 0,
  }));
  return (
    <>
      <div className="grid grid-4">
        <Tile label="Decisions recorded" value={num(stats.total)} sub={Object.entries(stats.by_channel).map(([k, v]) => `${num(v)} ${k}`).join(" · ")} />
        <Tile label="Approval rate" value={pct(approvals / stats.total)} sub={`Hold-out benchmark ${pct(report.test_decision_mix.APPROVE)}`} />
        <Tile label="Average P(high risk)" value={pct(stats.avg_high_risk_probability)} sub="Probability of tier P3 or P4" />
        <Tile label="Data-quality flags" value={num(stats.with_data_quality_warnings)} sub={`${pct(stats.with_data_quality_warnings / stats.total)} of decisions`} />
      </div>

      <Card title="Decision mix" subtitle="Share of applicants by recommendation">
        <DecisionShare counts={stats.by_decision} />
      </Card>

      <div className="grid grid-2">
        <Card title="Risk tier mix" subtitle="Live decisions compared with the training population">
          <PairedBars data={tiers} aLabel="Live" bLabel="Training reference" format={(v) => pct(v, 0)} />
        </Card>
        <Card title="Top reasons behind declines and reviews" subtitle="How often each factor was among an applicant's top three reasons">
          {stats.top_adverse_reasons.length ? (
            <RankedBars
              data={stats.top_adverse_reasons.slice(0, 8).map(([name, value]) => ({ name, value }))}
              format={(v) => num(v)}
              valueLabel="Applicants"
            />
          ) : <div className="empty">No declines or reviews yet.</div>}
        </Card>
      </div>

      <Card title="Latest decisions" actions={<Link to="/decisions" className="small">View all →</Link>}>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Time</th><th>Applicant</th><th>Decision</th><th>Tier</th><th className="r">P(high risk)</th><th>Main reason</th></tr></thead>
            <tbody>
              {recent.items.map((d) => (
                <tr key={d.id}>
                  <td className="nowrap muted">{dateTime(d.ts)}</td>
                  <td className="mono">{d.applicant_id ?? "—"}</td>
                  <td><DecisionBadge decision={d.decision} /></td>
                  <td><TierChip tier={d.risk_tier} /></td>
                  <td className="r">{pct(d.high_risk_probability)}</td>
                  <td>{d.reasons[0]?.label ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
