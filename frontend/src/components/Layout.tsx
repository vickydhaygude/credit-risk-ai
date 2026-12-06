import { useEffect, useState, type ReactNode } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { api, getApiKey, setApiKey } from "../lib/api";
import { applyTheme, loadTheme, type ThemePref } from "../lib/theme";
import { IconAssess, IconBrand, IconList, IconModel, IconOverview, IconPulse, IconScale, IconUpload } from "./icons";

const NAV: { to: string; label: string; icon: ReactNode }[] = [
  { to: "/", label: "Overview", icon: <IconOverview /> },
  { to: "/assess", label: "New assessment", icon: <IconAssess /> },
  { to: "/batch", label: "Batch scoring", icon: <IconUpload /> },
  { to: "/decisions", label: "Decisions", icon: <IconList /> },
  { to: "/model", label: "Model", icon: <IconModel /> },
  { to: "/fairness", label: "Fairness", icon: <IconScale /> },
  { to: "/monitoring", label: "Monitoring", icon: <IconPulse /> },
];

export default function Layout() {
  const [theme, setTheme] = useState<ThemePref>(loadTheme());
  const [health, setHealth] = useState<{ ok: boolean; version?: string }>({ ok: true });
  const [hasKey, setHasKey] = useState(!!getApiKey());

  useEffect(() => applyTheme(theme), [theme]);
  useEffect(() => {
    let alive = true;
    const ping = () =>
      api.ready()
        .then((r) => alive && setHealth({ ok: true, version: r.model_version }))
        .catch(() => alive && setHealth({ ok: false }));
    ping();
    const t = window.setInterval(ping, 30_000);
    return () => { alive = false; window.clearInterval(t); };
  }, []);

  const editKey = () => {
    const v = window.prompt("API key (leave empty to clear). Stored in this browser only.", getApiKey() ?? "");
    if (v === null) return;
    setApiKey(v.trim() || null);
    setHasKey(!!v.trim());
    window.location.reload();
  };

  return (
    <div className="shell">
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand">
          <span className="brand-mark"><IconBrand /></span>
          <span>Credit Risk AI<small>Decisioning console</small></span>
        </div>
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} end={n.to === "/"} className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
            {n.icon}
            {n.label}
          </NavLink>
        ))}
        <div className="sidebar-foot">
          <div className="segmented" role="group" aria-label="Theme">
            {(["system", "light", "dark"] as ThemePref[]).map((t) => (
              <button key={t} aria-pressed={theme === t} onClick={() => setTheme(t)}>{t[0].toUpperCase() + t.slice(1)}</button>
            ))}
          </div>
          <button className="btn btn-sm btn-ghost" style={{ justifyContent: "flex-start", paddingLeft: 0 }} onClick={editKey}>
            {hasKey ? "API key set · change" : "Set API key"}
          </button>
          <a className="small" href="/docs" target="_blank" rel="noreferrer">API documentation ↗</a>
        </div>
      </aside>
      <div className="main">
        <header className="topbar">
          <span className="small muted">
            Serving model <code>{health.version ?? "…"}</code>
          </span>
          <span className={`badge ${health.ok ? "ok" : "alert"}`} role="status">
            <span aria-hidden style={{ width: 7, height: 7, borderRadius: 9, background: "currentColor", display: "inline-block" }} />
            {health.ok ? "API online" : "API unreachable"}
          </span>
        </header>
        <Outlet />
      </div>
    </div>
  );
}
