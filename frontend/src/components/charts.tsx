// Shared chart pieces built on Recharts, styled from CSS tokens.
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ChartTooltipBox } from "./ui";

const TICK = { fontSize: 12, fill: "var(--axis)" };

/** Grouped vertical bars comparing two series across ordered categories (e.g. tiers). */
export function PairedBars({ data, aLabel, bLabel, format, height = 240 }: {
  data: { name: string; a: number; b: number }[];
  aLabel: string;
  bLabel: string;
  format: (v: number) => string;
  height?: number;
}) {
  return (
    <div>
      <div className="legend" style={{ marginBottom: 8 }}>
        <span><span className="sw" style={{ background: "var(--series-1)" }} />{aLabel}</span>
        <span><span className="sw" style={{ background: "var(--series-2)" }} />{bLabel}</span>
      </div>
      <div className="chart" style={{ height }}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 18, right: 8, bottom: 0, left: -8 }} barGap={2} barCategoryGap="28%">
            <CartesianGrid vertical={false} />
            <XAxis dataKey="name" tick={TICK} tickLine={false} />
            <YAxis tick={TICK} tickLine={false} axisLine={false} tickFormatter={format} width={48} />
            <Tooltip
              cursor={{ fill: "var(--surface-2)" }}
              content={({ active, payload, label }) =>
                active && payload?.length ? (
                  <ChartTooltipBox
                    title={label}
                    rows={[
                      { label: aLabel, value: format(payload[0].payload.a), color: "var(--series-1)" },
                      { label: bLabel, value: format(payload[0].payload.b), color: "var(--series-2)" },
                    ]}
                  />
                ) : null
              }
            />
            <Bar dataKey="a" fill="var(--series-1)" radius={[4, 4, 0, 0]} maxBarSize={36}>
              <LabelList dataKey="a" position="top" formatter={(v) => format(Number(v))} style={{ fontSize: 11, fill: "var(--text-2)" }} />
            </Bar>
            <Bar dataKey="b" fill="var(--series-2)" radius={[4, 4, 0, 0]} maxBarSize={36}>
              <LabelList dataKey="b" position="top" formatter={(v) => format(Number(v))} style={{ fontSize: 11, fill: "var(--text-2)" }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

/** Ranked horizontal bars for a single measure. Optional reference lines (thresholds). */
export function RankedBars({ data, format, valueLabel, height, refs = [], colorFor }: {
  data: { name: string; value: number; detail?: string }[];
  format: (v: number) => string;
  valueLabel: string;
  height?: number;
  refs?: { x: number; label: string }[];
  colorFor?: (d: { name: string; value: number }) => string;
}) {
  const h = height ?? Math.max(120, data.length * 30 + 30);
  return (
    <div className="chart" style={{ height: h }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 48, bottom: 4, left: 4 }} barCategoryGap={6}>
          <CartesianGrid horizontal={false} />
          <XAxis type="number" tick={TICK} tickLine={false} axisLine={false} tickFormatter={format} />
          <YAxis type="category" dataKey="name" tick={{ ...TICK, fill: "var(--text-2)" }} tickLine={false} axisLine={false} width={230} interval={0} />
          <Tooltip
            cursor={{ fill: "var(--surface-2)" }}
            content={({ active, payload }) =>
              active && payload?.length ? (
                <ChartTooltipBox
                  title={payload[0].payload.name}
                  rows={[{ label: valueLabel, value: format(payload[0].payload.value) },
                    ...(payload[0].payload.detail ? [{ label: "Feature", value: payload[0].payload.detail }] : [])]}
                />
              ) : null
            }
          />
          {refs.map((r) => (
            <ReferenceLine key={r.label} x={r.x} stroke="var(--text-3)" strokeWidth={1}
              label={{ value: r.label, position: "top", fill: "var(--text-3)", fontSize: 11 }} />
          ))}
          <Bar dataKey="value" radius={[0, 4, 4, 0]} maxBarSize={18} fill="var(--series-1)">
            {colorFor && data.map((d) => <Cell key={d.name} fill={colorFor(d)} />)}
            <LabelList dataKey="value" position="right" formatter={(v) => format(Number(v))} style={{ fontSize: 11, fill: "var(--text-2)" }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
