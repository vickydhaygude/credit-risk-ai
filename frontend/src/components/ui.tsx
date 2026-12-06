import type { ReactNode } from "react";
import type { Decision } from "../lib/api";
import { TIER_LABELS } from "../lib/format";
import { IconCheck, IconEye, IconWarn, IconX } from "./icons";

const DECISION_TEXT: Record<Decision, string> = { APPROVE: "Approve", MANUAL_REVIEW: "Manual review", DECLINE: "Decline" };
const DECISION_ICON: Record<Decision, ReactNode> = {
  APPROVE: <IconCheck aria-hidden />,
  MANUAL_REVIEW: <IconEye aria-hidden />,
  DECLINE: <IconX aria-hidden />,
};

export function DecisionBadge({ decision, large = false }: { decision: Decision; large?: boolean }) {
  return (
    <span className={`badge ${decision}${large ? " lg" : ""}`}>
      {DECISION_ICON[decision]}
      {DECISION_TEXT[decision]}
    </span>
  );
}
export const decisionText = (d: Decision) => DECISION_TEXT[d];

export function StatusBadge({ status }: { status: "ok" | "warn" | "alert" }) {
  const text = { ok: "Stable", warn: "Watch", alert: "Alert" }[status];
  const icon = status === "ok" ? <IconCheck aria-hidden /> : status === "warn" ? <IconWarn aria-hidden /> : <IconX aria-hidden />;
  return <span className={`badge ${status}`}>{icon}{text}</span>;
}

export function TierChip({ tier, showLabel = true }: { tier: string; showLabel?: boolean }) {
  return (
    <span className="tier-chip">
      <span className={`tier-dot ${tier}`} aria-hidden />
      {tier}
      {showLabel && <span className="muted" style={{ fontWeight: 400 }}>{TIER_LABELS[tier] ?? ""}</span>}
    </span>
  );
}

export function Card({ title, subtitle, actions, children, className = "" }: {
  title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <div className="card-head">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p>{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export function Tile({ label, value, sub }: { label: ReactNode; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

export function PageHead({ title, description, actions }: { title: string; description?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {actions}
    </div>
  );
}

export function ErrorBox({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  return (
    <div className="alert error" role="alert">
      <IconWarn aria-hidden />
      <div style={{ flex: 1 }}>
        {error.message}
        {error.message.includes("API-Key") && <div className="small">Set an API key with the key button in the sidebar.</div>}
      </div>
      {onRetry && <button className="btn btn-sm" onClick={onRetry}>Retry</button>}
    </div>
  );
}

export function Skeleton({ height = 18, width = "100%" }: { height?: number; width?: number | string }) {
  return <div className="skeleton" style={{ height, width }} />;
}

export function LoadingGrid({ tiles = 4 }: { tiles?: number }) {
  return (
    <div className="grid grid-4">
      {Array.from({ length: tiles }).map((_, i) => (
        <div className="tile" key={i}><Skeleton width="50%" /><div style={{ height: 10 }} /><Skeleton height={28} width="70%" /></div>
      ))}
    </div>
  );
}

export function DecisionShare({ counts }: { counts: Partial<Record<Decision, number>> }) {
  const order: Decision[] = ["APPROVE", "MANUAL_REVIEW", "DECLINE"];
  const total = order.reduce((s, d) => s + (counts[d] ?? 0), 0) || 1;
  return (
    <div>
      <div className="sharebar" role="img" aria-label={order.map((d) => `${DECISION_TEXT[d]} ${(((counts[d] ?? 0) / total) * 100).toFixed(1)}%`).join(", ")}>
        {order.map((d) => (counts[d] ?? 0) > 0 && (
          <div key={d} className={d} style={{ width: `${((counts[d] ?? 0) / total) * 100}%` }} title={`${DECISION_TEXT[d]}: ${counts[d]}`} />
        ))}
      </div>
      <div className="legend" style={{ marginTop: 10 }}>
        {order.map((d) => (
          <span key={d}>
            <DecisionBadge decision={d} />{" "}
            <b className="num">{(((counts[d] ?? 0) / total) * 100).toFixed(1)}%</b>{" "}
            <span className="muted num">({(counts[d] ?? 0).toLocaleString()})</span>
          </span>
        ))}
      </div>
    </div>
  );
}

export function ChartTooltipBox({ title, rows }: { title: ReactNode; rows: { label: ReactNode; value: ReactNode; color?: string }[] }) {
  return (
    <div className="chart-tooltip">
      <div className="t">{title}</div>
      {rows.map((r, i) => (
        <div className="row" key={i}>
          <span>{r.color && <span className="sw" style={{ background: r.color }} />}{r.label}</span>
          <b className="num">{r.value}</b>
        </div>
      ))}
    </div>
  );
}
