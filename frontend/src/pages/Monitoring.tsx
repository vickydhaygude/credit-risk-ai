import { useState } from "react";
import { PairedBars, RankedBars } from "../components/charts";
import { IconRefresh } from "../components/icons";
import { Card, ErrorBox, LoadingGrid, PageHead, StatusBadge, Tile } from "../components/ui";
import { api } from "../lib/api";
import { dec, num, pct, TIER_LABELS } from "../lib/format";
import { useAsync } from "../lib/useAsync";

export default function Monitoring() {
  const [span, setSpan] = useState(5000);
  const { data, error, loading, reload } = useAsync(() => api.drift(span), [span]);
  return (
    <main className="page">
      <PageHead
        title="Monitoring"
        description="Population Stability Index (PSI) of recent applicants against the training population. Below 0.10 is stable, 0.10–0.25 worth watching, 0.25 and above calls for investigation or retraining."
        actions={
          <div className="toolbar">
            <select value={span} onChange={(e) => setSpan(Number(e.target.value))} aria-label="Window">
              <option value={500}>Last 500 decisions</option>
              <option value={5000}>Last 5,000 decisions</option>
              <option value={50000}>Last 50,000 decisions</option>
            </select>
            <button className="btn" onClick={reload}><IconRefresh aria-hidden />Refresh</button>
          </div>
        }
      />
      {error && <ErrorBox error={error} onRetry={reload} />}
      {loading && !data && <LoadingGrid tiles={3} />}
      {data?.status === "insufficient_data" && (
        <div className="card empty"><h2>Not enough data yet</h2><p>{data.rows} decisions recorded for this model; drift needs at least {data.min_rows}.</p></div>
      )}
      {data?.status === "ok" && data.features && data.predictions && data.thresholds && (
        <>
          <div className="grid grid-3">
            <div className="tile">
              <div className="label">Input drift</div>
              <div style={{ display: "flex", gap: 10, alignItems: "center", marginTop: 4 }}><span className="value">{dec(data.features.max_psi, 3)}</span><StatusBadge status={data.features.overall_status} /></div>
              <div className="sub">Highest PSI across {Object.keys(data.features.features).length} inputs</div>
            </div>
            <div className="tile">
              <div className="label">Prediction drift</div>
              <div style={{ display: "flex", gap: 10, alignItems: "center", marginTop: 4 }}><span className="value">{dec(data.predictions.psi, 3)}</span><StatusBadge status={data.predictions.status} /></div>
              <div className="sub">PSI of the risk-tier mix</div>
            </div>
            <Tile label="Decisions analysed" value={num(data.features.rows)} sub={`Model ${data.model_version}`} />
          </div>
          <div className="grid grid-2">
            <Card title="Inputs with the most drift" subtitle="PSI per input; lines mark the watch and alert thresholds">
              <RankedBars
                data={Object.entries(data.features.features).slice(0, 12).map(([name, f]) => ({ name, value: f.psi }))}
                format={(v) => dec(v, 3)}
                valueLabel="PSI"
                refs={[{ x: data.thresholds.warn, label: "watch" }, { x: data.thresholds.alert, label: "alert" }]}
              />
            </Card>
            <Card title="Risk tier mix" subtitle="Recent predictions against the training reference">
              <PairedBars
                data={Object.keys(data.predictions.expected).map((c) => ({ name: `${c} · ${TIER_LABELS[c]}`, a: data.predictions!.actual[c] ?? 0, b: data.predictions!.expected[c] }))}
                aLabel="Recent"
                bLabel="Training reference"
                format={(v) => pct(v, 0)}
              />
            </Card>
          </div>
          <Card title="All inputs">
            <div className="table-wrap">
              <table>
                <thead><tr><th>Input</th><th className="r">PSI</th><th>Status</th><th>Unseen categories</th></tr></thead>
                <tbody>
                  {Object.entries(data.features.features).map(([name, f]) => (
                    <tr key={name}><td className="mono">{name}</td><td className="r">{dec(f.psi, 4)}</td><td><StatusBadge status={f.status} /></td><td>{f.unseen_categories?.join(", ") || ""}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </main>
  );
}
