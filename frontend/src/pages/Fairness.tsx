import { PairedBars } from "../components/charts";
import { IconWarn } from "../components/icons";
import { Card, ErrorBox, LoadingGrid, PageHead, StatusBadge } from "../components/ui";
import { api } from "../lib/api";
import { dec, num, pct } from "../lib/format";
import { useAsync } from "../lib/useAsync";

const ATTR_LABEL: Record<string, string> = { GENDER: "Gender", MARITALSTATUS: "Marital status", AGE: "Age band" };

export default function Fairness() {
  const { data, error, loading, reload } = useAsync(() => api.report());
  return (
    <main className="page">
      <PageHead
        title="Fairness audit"
        description="Outcomes by group on the hold-out set. Gender and marital status are not model inputs; they are kept only to check outcomes. The four-fifths rule flags an approval-rate ratio below 0.80."
      />
      {error && <ErrorBox error={error} onRetry={reload} />}
      {loading && !data && <LoadingGrid tiles={3} />}
      {data && (
        <>
          <div className="grid grid-3">
            {Object.entries(data.fairness).map(([attr, res]) => {
              const di = res.approval_disparate_impact_ratio;
              return (
                <div className="tile" key={attr}>
                  <div className="label">{ATTR_LABEL[attr] ?? attr} · approval-rate ratio</div>
                  <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 4 }}>
                    <span className="value">{dec(di, 2)}</span>
                    {di !== null && <StatusBadge status={di >= 0.8 ? "ok" : "warn"} />}
                  </div>
                  <div className="sub">Lowest group approval rate ÷ highest</div>
                </div>
              );
            })}
          </div>
          <div className="alert info">
            <IconWarn aria-hidden />
            <div>
              A low ratio is a prompt to investigate, not proof of bias. Compare approval rates with each group's <b>actual</b> high-risk rate:
              where they move together, the gap reflects observed risk. Review with compliance before deployment.
            </div>
          </div>
          {Object.entries(data.fairness).map(([attr, res]) => {
            const groups = Object.entries(res.groups);
            return (
              <Card key={attr} title={ATTR_LABEL[attr] ?? attr} subtitle="Approval rate against the share of the group that is actually high risk">
                <div className="grid grid-2">
                  <PairedBars
                    data={groups.map(([g, r]) => ({ name: g, a: r.approval_rate, b: r.actual_high_risk_rate }))}
                    aLabel="Approval rate"
                    bLabel="Actual high-risk rate"
                    format={(v) => pct(v, 0)}
                    height={220}
                  />
                  <div className="table-wrap">
                    <table>
                      <thead><tr><th>Group</th><th className="r">Applicants</th><th className="r">Approved</th><th className="r">Actual high risk</th><th className="r">TPR</th><th className="r">FPR</th></tr></thead>
                      <tbody>
                        {groups.map(([g, r]) => (
                          <tr key={g}>
                            <td>{g}</td><td className="r">{num(r.n)}</td><td className="r">{pct(r.approval_rate)}</td>
                            <td className="r">{pct(r.actual_high_risk_rate)}</td><td className="r">{pct(r.true_positive_rate)}</td><td className="r">{pct(r.false_positive_rate)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="small muted">TPR: share of truly high-risk applicants the model flags. FPR: share of low-risk applicants it wrongly flags.</p>
                  </div>
                </div>
              </Card>
            );
          })}
        </>
      )}
    </main>
  );
}
