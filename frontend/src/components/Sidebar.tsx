import { Activity, Gauge, GitBranch, Upload, Waves } from "lucide-react";
import type { DatasetItem, ViewId } from "../types";
import { shortId } from "../utils/format";

function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 40 40" aria-hidden="true">
      <rect x="0.75" y="0.75" width="38.5" height="38.5" rx="3" fill="#ECE8DE" stroke="#3B454E" strokeWidth="1.5" />
      <g stroke="#C9C3B6" strokeWidth="0.7">
        <path d="M6 13.5h28M6 20h28M6 26.5h28" />
        <path d="M13.5 6v28M20 6v28M26.5 6v28" />
      </g>
      <path
        d="M4 24.5h5.5l2.6-9.5 4.1 15 3.8-12.3 2.8 6.8H36"
        fill="none"
        stroke="#D8451F"
        strokeWidth="2.2"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx="33.8" cy="24.5" r="1.8" fill="#D8451F" />
    </svg>
  );
}

function itemMeta(item: DatasetItem): string {
  switch (item.kind) {
    case "run":
      return `run · c=${item.data.concurrency} · ${shortId(item.data.run_id, 4)}`;
    case "comparison":
      return `compare · ${item.data.runs.length} runs`;
    case "profile":
      return `profile · ${item.data.operators.length} ops`;
    case "trace":
      return `trace · ${item.data.traceEvents?.length ?? 0} events`;
  }
}

function itemDisplayName(item: DatasetItem): string {
  switch (item.kind) {
    case "run":
      return `${item.data.backend} · c=${item.data.concurrency}`;
    case "comparison":
      return item.name.replace(/\.json$/, "");
    case "profile":
      return item.name.replace(/_result\.json$|\.json$/, "").replace(/_/g, " ");
    case "trace":
      return item.name.replace(/\.json$/, "");
  }
}

const KIND_LETTER: Record<DatasetItem["kind"], string> = {
  run: "R",
  comparison: "C",
  profile: "P",
  trace: "T",
};

export function Sidebar({
  view,
  onNavigate,
  datasets,
  highlightIds,
  onSelectItem,
  onImport,
  loading,
  liveSampleCount,
  liveConnected,
}: {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
  datasets: DatasetItem[];
  highlightIds: Set<string>;
  onSelectItem: (item: DatasetItem) => void;
  onImport: () => void;
  loading: boolean;
  liveSampleCount: number;
  liveConnected: boolean;
}) {
  const counts = {
    pipeline: liveConnected ? 4 : 0,
    monitoring:
      (liveConnected ? 1 : 0) +
      datasets.filter(
        (d) => (d.kind === "run" || d.kind === "profile") && (d.data.system_samples?.length ?? 0) > 0,
      ).length,
    benchmarking: datasets.filter((d) => d.kind === "run" || d.kind === "comparison").length,
    tracing: datasets.filter((d) => d.kind === "profile" || d.kind === "trace").length,
  };

  const navItems: Array<{ id: ViewId; label: string; sub: string; icon: JSX.Element; count: number }> = [
    {
      id: "pipeline",
      label: "Data Pipeline",
      sub: liveConnected ? `live · ${liveSampleCount} samples` : "metrics flow",
      icon: <GitBranch size={17} />,
      count: counts.pipeline,
    },
    { id: "monitoring", label: "Monitoring", sub: "host telemetry", icon: <Activity size={17} />, count: counts.monitoring },
    { id: "benchmarking", label: "Benchmarking", sub: "runs & sweeps", icon: <Gauge size={17} />, count: counts.benchmarking },
    { id: "tracing", label: "Tracing", sub: "profiles & timelines", icon: <Waves size={17} />, count: counts.tracing },
  ];

  const grouped: Array<{ kind: DatasetItem["kind"]; title: string; items: DatasetItem[] }> = [
    { kind: "comparison", title: "Comparisons", items: datasets.filter((d) => d.kind === "comparison") },
    { kind: "run", title: "Runs", items: datasets.filter((d) => d.kind === "run") },
    { kind: "profile", title: "Profiles", items: datasets.filter((d) => d.kind === "profile") },
    { kind: "trace", title: "Traces", items: datasets.filter((d) => d.kind === "trace") },
  ];

  return (
    <aside className="chassis">
      <div className="brand">
        <BrandMark />
        <div className="brand-text">
          <div className="brand-name">InferBench</div>
          <div className="brand-sub mono">TORCHTRACE · WORKBENCH</div>
        </div>
      </div>

      <nav className="nav" aria-label="Workbench sections">
        <div className="rail-label mono">Workbench</div>
        {navItems.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`nav-item ${view === item.id ? "is-active" : ""}`}
            onClick={() => onNavigate(item.id)}
            aria-current={view === item.id ? "page" : undefined}
          >
            <span className="nav-icon">{item.icon}</span>
            <span className="nav-text">
              <span className="nav-label">{item.label}</span>
              <span className="nav-sub mono">{item.sub}</span>
            </span>
            <span className="nav-count mono">{item.count}</span>
          </button>
        ))}
      </nav>

      <div className="library">
        <div className="rail-label-row">
          <span className="rail-label mono">Library</span>
          <span className="library-total mono">{loading ? "…" : datasets.length}</span>
        </div>
        <div className="library-scroll">
          {datasets.length === 0 && !loading && (
            <div className="library-empty">
              No artifacts loaded. Start <code>inferbench serve</code> or import real InferBench JSON files.
            </div>
          )}
          {grouped.map((group) =>
            group.items.length === 0 ? null : (
              <div className="lib-group" key={group.kind}>
                <div className="lib-group-title mono">{group.title}</div>
                {group.items.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    className={`lib-item ${highlightIds.has(item.id) ? "is-active" : ""}`}
                    onClick={() => onSelectItem(item)}
                    title={`${item.name} — ${itemMeta(item)}`}
                  >
                    <span className={`lib-kind lib-kind-${item.kind} mono`}>{KIND_LETTER[item.kind]}</span>
                    <span className="lib-text">
                      <span className="lib-name">{itemDisplayName(item)}</span>
                      <span className="lib-meta mono">
                        {itemMeta(item)}
                        {item.source === "imported" ? " · import" : " · disk"}
                      </span>
                    </span>
                  </button>
                ))}
              </div>
            ),
          )}
        </div>
        <button type="button" className="import-btn" onClick={onImport}>
          <Upload size={14} aria-hidden="true" />
          Import JSON
          <span className="import-hint mono">or drop files</span>
        </button>
      </div>

      <footer className="chassis-foot mono">
        <span>v0.1.0</span>
        <span>REAL TELEMETRY</span>
      </footer>
    </aside>
  );
}
