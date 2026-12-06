import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Reason } from "../lib/api";
import { ChartTooltipBox } from "./ui";

/**
 * Diverging bars: each factor's effect on risk. Contributions are measured toward the predicted tier,
 * so they are re-signed into "raises risk" / "lowers risk" to read the same way for every applicant.
 */
export function ContributionChart({ reasons, mitigating, predictedHighRisk }: {
  reasons: Reason[];
  mitigating: Reason[];
  predictedHighRisk: boolean;
}) {
  const rows = [...reasons, ...mitigating]
    .filter((r) => typeof r.contribution === "number")
    .map((r) => {
      const effect = (predictedHighRisk ? 1 : -1) * (r.contribution as number);
      return { name: r.label, effect, value: r.display_value, typical: r.typical_value };
    })
    .sort((a, b) => b.effect - a.effect);
  const max = Math.max(...rows.map((r) => Math.abs(r.effect)), 0.01);

  return (
    <div>
      <div className="legend" style={{ marginBottom: 8 }}>
        <span><span className="sw" style={{ background: "var(--diverge-up)" }} />Raises risk</span>
        <span><span className="sw" style={{ background: "var(--diverge-down)" }} />Lowers risk</span>
      </div>
      <div className="chart" style={{ height: rows.length * 34 + 36 }}>
        <ResponsiveContainer>
          <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }} barCategoryGap={7}>
            <CartesianGrid horizontal={false} />
            <XAxis type="number" domain={[-max * 1.05, max * 1.05]} tick={false} axisLine={false} tickLine={false} height={8} />
            <YAxis type="category" dataKey="name" width={250} interval={0} tickLine={false} axisLine={false}
              tick={{ fontSize: 12, fill: "var(--text-2)" }} />
            <ReferenceLine x={0} stroke="var(--border-strong)" />
            <Tooltip
              cursor={{ fill: "var(--surface-2)" }}
              content={({ active, payload }) =>
                active && payload?.length ? (
                  <ChartTooltipBox
                    title={payload[0].payload.name}
                    rows={[
                      { label: "Applicant", value: payload[0].payload.value },
                      { label: "Typical applicant", value: payload[0].payload.typical },
                      { label: "Effect", value: payload[0].payload.effect > 0 ? "Raises risk" : "Lowers risk",
                        color: payload[0].payload.effect > 0 ? "var(--diverge-up)" : "var(--diverge-down)" },
                    ]}
                  />
                ) : null
              }
            />
            <Bar dataKey="effect" maxBarSize={16} radius={3}>
              {rows.map((r) => <Cell key={r.name} fill={r.effect > 0 ? "var(--diverge-up)" : "var(--diverge-down)"} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="small muted" style={{ margin: "6px 0 0" }}>
        Bar length is each factor's contribution to this applicant's score (SHAP), relative to the typical applicant.
      </p>
    </div>
  );
}
