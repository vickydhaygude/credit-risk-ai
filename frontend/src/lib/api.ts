// Typed client for the Credit Risk API. All calls are same-origin.

export type Decision = "APPROVE" | "MANUAL_REVIEW" | "DECLINE";

export interface Reason {
  feature?: string;
  label: string;
  value?: unknown;
  display_value: string;
  typical_value: string;
  contribution?: number;
  direction?: "increases" | "decreases";
  text: string;
}

export interface Explanation {
  predicted_class: string;
  summary: string;
  reasons: Reason[];
  mitigating_factors: Reason[];
  contribution_space: string;
}

export interface ScoreResult {
  applicant_id: string | null;
  model_version: string;
  risk_tier: string;
  risk_label: string;
  decision: Decision;
  high_risk_probability: number;
  risk_index: number;
  probabilities: Record<string, number>;
  data_quality_warnings: string[];
  explanation: Explanation | null;
  narrative: { text: string; source: string } | null;
}

export interface SchemaField {
  name: string;
  label: string;
  description?: string;
  kind?: string;
  type: "number" | "category";
  typical?: number | string | null;
  min?: number;
  max?: number;
  options?: string[];
  importance: number;
}

export interface DecisionRow {
  id: number;
  ts: string;
  request_id: string;
  channel: string;
  model_version: string;
  applicant_id: string | null;
  risk_tier: string;
  risk_label: string;
  decision: Decision;
  high_risk_probability: number;
  risk_index: number;
  summary: string | null;
  reasons: Pick<Reason, "label" | "display_value" | "typical_value" | "text">[];
  warnings: string[];
  inputs?: Record<string, unknown>;
}

export interface Stats {
  total: number;
  by_decision: Partial<Record<Decision, number>>;
  by_tier: Record<string, number>;
  by_channel: Record<string, number>;
  avg_high_risk_probability: number | null;
  with_data_quality_warnings: number;
  top_adverse_reasons: [string, number][];
  model_version: string;
}

export interface Metrics {
  accuracy: number;
  f1_macro: number;
  f1_weighted: number;
  log_loss: number;
  roc_auc_ovr_macro: number;
  high_risk: { roc_auc: number; gini: number; ks: number; brier: number };
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix: number[][];
}

export interface FairnessGroup {
  n: number;
  approval_rate: number;
  actual_high_risk_rate: number;
  mean_predicted_high_risk: number;
  true_positive_rate: number | null;
  false_positive_rate: number | null;
}

export interface ModelReport {
  version: string;
  champion: string;
  trained_at: string;
  training_seconds: number;
  classes: string[];
  class_labels: Record<string, string>;
  high_risk_classes: string[];
  cv_results: Record<string, Record<string, { mean: number; std: number }>>;
  test_results: Record<string, Metrics>;
  test_decision_mix: Partial<Record<Decision, number>>;
  fairness: Record<string, { groups: Record<string, FairnessGroup>; approval_disparate_impact_ratio: number | null }>;
  data: { rows_total: number; rows_train: number; rows_test: number; class_distribution: Record<string, number>; lineage_sha256: Record<string, string> };
  selection_report: {
    dropped_missing: Record<string, number>;
    excluded: string[];
    vif_dropped: string[];
    numeric_selected: string[];
    categorical_selected: string[];
    chi2_pvalues: Record<string, number>;
  };
  global_importance: { feature: string; label: string; share: number }[];
  config: { features: { include_credit_score: boolean; exclude: string[] }; training: { cv_folds: number; selection_metric: string; class_weight: string | null } };
  decision_policy: { approve_max_high_risk_prob: number; decline_min_high_risk_prob: number; max_missing_fraction_for_auto_approve: number };
  environment: Record<string, string>;
  model_sha256: string;
  reference_prediction_distribution: Record<string, number>;
}

export interface ModelVersion {
  version: string;
  champion: string;
  trained_at: string;
  f1_macro: number;
  high_risk_auc: number;
  active: boolean;
}

export interface DriftResponse {
  status: "ok" | "insufficient_data";
  rows?: number;
  min_rows?: number;
  model_version?: string;
  thresholds?: { warn: number; alert: number };
  features?: {
    rows: number;
    overall_status: "ok" | "warn" | "alert";
    max_psi: number;
    features: Record<string, { psi: number; status: "ok" | "warn" | "alert"; unseen_categories?: string[] }>;
  };
  predictions?: { psi: number; status: "ok" | "warn" | "alert"; expected: Record<string, number>; actual: Record<string, number> };
}

export interface UploadResponse {
  request_id: string;
  latency_ms: number;
  count: number;
  summary: { by_decision: Partial<Record<Decision, number>>; by_tier: Record<string, number> };
  missing_columns: string[];
  results: (Omit<ScoreResult, "explanation" | "narrative"> & { summary: string; top_reasons: string[] })[];
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const KEY_STORAGE = "credit-risk-api-key";

export function getApiKey(): string | null {
  try {
    return localStorage.getItem(KEY_STORAGE);
  } catch {
    return null;
  }
}

export function setApiKey(key: string | null) {
  try {
    if (key) localStorage.setItem(KEY_STORAGE, key);
    else localStorage.removeItem(KEY_STORAGE);
  } catch {
    /* storage unavailable: key lasts for this page only */
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const key = getApiKey();
  if (key) headers.set("X-API-Key", key);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const resp = await fetch(path, { ...init, headers });
  const text = await resp.text();
  const body = text ? JSON.parse(text) : null;
  if (!resp.ok) {
    const detail = body?.detail;
    const message = typeof detail === "string"
      ? detail
      : Array.isArray(detail)
        ? detail.map((d: { loc?: string[]; msg: string }) => `${(d.loc ?? []).slice(-1)[0] ?? ""}: ${d.msg}`).join("; ")
        : `Request failed (${resp.status})`;
    throw new ApiError(resp.status, message);
  }
  return body as T;
}

const qs = (params: Record<string, string | number | undefined | null>) => {
  const s = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") s.set(k, String(v));
  const out = s.toString();
  return out ? `?${out}` : "";
};

export const api = {
  ready: () => request<{ status: string; model_version: string }>("/health/ready"),
  model: () => request<{ version: string; champion: string; narrative_llm_available: boolean }>("/v1/model"),
  report: () => request<ModelReport>("/v1/model/report"),
  versions: () => request<ModelVersion[]>("/v1/model/versions"),
  schema: () => request<{ fields: SchemaField[]; examples: Record<string, Record<string, unknown>> }>("/v1/model/schema"),
  score: (applicant: Record<string, unknown>, includeNarrative: boolean) =>
    request<{ request_id: string; latency_ms: number; result: ScoreResult }>("/v1/score", {
      method: "POST",
      body: JSON.stringify({ applicant, include_narrative: includeNarrative }),
    }),
  upload: (file: File, internal: File | null) => {
    const form = new FormData();
    form.append("file", file);
    if (internal) form.append("internal", internal);
    return request<UploadResponse>("/v1/score/upload", { method: "POST", body: form });
  },
  decisions: (p: { limit?: number; offset?: number; decision?: string; tier?: string; q?: string }) =>
    request<{ total: number; items: DecisionRow[] }>(`/v1/decisions${qs(p)}`),
  decision: (id: number) => request<DecisionRow>(`/v1/decisions/${id}`),
  stats: () => request<Stats>("/v1/stats"),
  drift: (lastN = 5000) => request<DriftResponse>(`/v1/monitoring/drift${qs({ last_n: lastN })}`),
};
