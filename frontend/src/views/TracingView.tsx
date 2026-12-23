import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Binary,
  ChevronDown,
  ChevronUp,
  Flame,
  Layers,
  ListFilter,
  Search,
  Timer,
  TriangleAlert,
  Waves,
} from "lucide-react";
import type { DatasetItem, LayerStats, OperatorStats, ProfileResult } from "../types";
import { basename, fmtBytes, fmtNum, fmtTimestamp, formatShapes, shortId } from "../utils/format";
import { CHANNEL_COLORS, PALETTE } from "../utils/palette";
import { findTraceForProfile } from "../utils/data";
import { HBarList } from "../components/charts";
import { TraceTimeline } from "../components/TraceTimeline";
import { ChannelLegend, Chip, EmptyState, PageHeader, Panel, Readout, Segmented, Select } from "../components/ui";

type ProfileItem = DatasetItem & { kind: "profile" };
type TraceItem = DatasetItem & { kind: "trace" };

interface Props {
  profiles: ProfileItem[];
  traces: TraceItem[];
  selectedProfileId: string | null;
  onSelectProfile: (id: string) => void;
  focusTraceId?: string | null;
}

type TableTab = "operators" | "layers";
type OperatorSortKey =
  | "name"
  | "call_count"
  | "cpu_total_us"
  | "cpu_self_us"
  | "cuda_total_us"
  | "cuda_self_us"
  | "cpu_memory_bytes";

function findingKind(text: string): { label: string; tone: "signal" | "blue" | "amber" | "neutral"; icon: JSX.Element } {
  const lower = text.toLowerCase();
  if (lower.includes("hotspot operator")) {
    return { label: "Operator hotspot", tone: "signal", icon: <Flame size={14} /> };
  }
  if (lower.includes("top layer")) {
    return { label: "Layer cost", tone: "blue", icon: <Layers size={14} /> };
  }
  if (lower.includes("memory") || lower.includes("rss") || lower.includes("cuda")) {
    return { label: "Memory", tone: "amber", icon: <TriangleAlert size={14} /> };
  }
  return { label: "Observation", tone: "neutral", icon: <Activity size={14} /> };
}

function OperatorSortHead({
  label,
  k,
  sort,
  onSort,
}: {
  label: string;
  k: OperatorSortKey;
  sort: { key: OperatorSortKey; dir: "asc" | "desc" };
  onSort: (key: OperatorSortKey) => void;
}) {
  const active = sort.key === k;
  return (
    <th aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}>
      <button type="button" className={`th-sort ${active ? "is-active" : ""}`} onClick={() => onSort(k)}>
        {label}
        {active ? sort.dir === "asc" ? <ChevronUp size={12} /> : <ChevronDown size={12} /> : null}
      </button>
    </th>
  );
}

function OperatorsTab({
  operators,
  cudaEnabled,
  search,
  onSearch,
}: {
  operators: OperatorStats[];
  cudaEnabled: boolean;
  search: string;
  onSearch: (value: string) => void;
}) {
  const [sort, setSort] = useState<{ key: OperatorSortKey; dir: "asc" | "desc" }>({
    key: "cpu_self_us",
    dir: "desc",
  });

  const totalSelf = useMemo(
    () => operators.reduce((sum, op) => sum + op.cpu_self_us, 0) || 1,
    [operators],
  );

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = q ? operators.filter((op) => op.name.toLowerCase().includes(q)) : operators;
    const get = (op: OperatorStats): number | string => {
      if (sort.key === "name") return op.name;
      return op[sort.key] as number;
    };
    return [...filtered].sort((a, b) => {
      const va = get(a);
      const vb = get(b);
      if (typeof va === "string" && typeof vb === "string") {
        return sort.dir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      const diff = Number(va) - Number(vb);
      return sort.dir === "asc" ? diff : -diff;
    });
  }, [operators, search, sort]);

  const toggleSort = (key: OperatorSortKey) => {
    setSort((cur) => (cur.key === key ? { key, dir: cur.dir === "asc" ? "desc" : "asc" } : { key, dir: key === "name" ? "asc" : "desc" }));
  };

  return (
    <>
      <div className="table-toolbar">
        <label className="search-field">
          <Search size={14} aria-hidden="true" />
          <input
            type="text"
            value={search}
            onChange={(e) => onSearch(e.target.value)}
            placeholder="Filter operators by name…"
            aria-label="Filter operators"
          />
        </label>
        <span className="table-count mono">
          {rows.length} of {operators.length} operators
        </span>
      </div>
      <div className="table-scroll table-scroll-tall">
        <table className="data-table operator-table">
          <thead>
            <tr>
              <th className="align-left">#</th>
              <th className="align-left">
                <button type="button" className={`th-sort ${sort.key === "name" ? "is-active" : ""}`} onClick={() => toggleSort("name")}>
                  Operator {sort.key === "name" ? sort.dir === "asc" ? <ChevronUp size={12} /> : <ChevronDown size={12} /> : null}
                </button>
              </th>
              <OperatorSortHead label="Calls" k="call_count" sort={sort} onSort={toggleSort} />
              <OperatorSortHead label="CPU total (ms)" k="cpu_total_us" sort={sort} onSort={toggleSort} />
              <OperatorSortHead label="CPU self (ms)" k="cpu_self_us" sort={sort} onSort={toggleSort} />
              <th>Self share</th>
              <OperatorSortHead label="CUDA total (ms)" k="cuda_total_us" sort={sort} onSort={toggleSort} />
              <OperatorSortHead label="CUDA self (ms)" k="cuda_self_us" sort={sort} onSort={toggleSort} />
              <OperatorSortHead label="CPU mem" k="cpu_memory_bytes" sort={sort} onSort={toggleSort} />
              <th className="align-left">Input shapes</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((op, index) => {
              const share = (op.cpu_self_us / totalSelf) * 100;
              return (
                <tr key={`${op.name}-${index}`}>
                  <td className="align-left mono muted">{String(index + 1).padStart(2, "0")}</td>
                  <td className="align-left mono op-name">{op.name}</td>
                  <td className="num mono">{op.call_count}</td>
                  <td className="num mono">{fmtNum(op.cpu_total_us / 1000, 3)}</td>
                  <td className="num mono strong">{fmtNum(op.cpu_self_us / 1000, 3)}</td>
                  <td className="num">
                    <span className="share-cell">
                      <span className="share-track">
                        <span
                          className="share-fill"
                          style={{ width: `${Math.min(100, share * 2.2)}%`, background: PALETTE.signal }}
                        />
                      </span>
                      <span className="mono">{share.toFixed(1)}%</span>
                    </span>
                  </td>
                  <td className={`num mono ${!cudaEnabled || op.cuda_total_us === 0 ? "muted" : ""}`}>
                    {cudaEnabled ? fmtNum(op.cuda_total_us / 1000, 3) : "—"}
                  </td>
                  <td className={`num mono ${!cudaEnabled || op.cuda_self_us === 0 ? "muted" : ""}`}>
                    {cudaEnabled ? fmtNum(op.cuda_self_us / 1000, 3) : "—"}
                  </td>
                  <td className="num mono">{fmtBytes(op.cpu_memory_bytes)}</td>
                  <td className="align-left mono shapes-cell">{formatShapes(op.input_shapes)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {rows.length === 0 && <div className="empty-inline">No operators match “{search}”.</div>}
      </div>
    </>
  );
}

function LayersTab({ layers }: { layers: LayerStats[] }) {
  const sorted = useMemo(() => [...layers].sort((a, b) => b.total_duration_ms - a.total_duration_ms), [layers]);
  const total = useMemo(() => sorted.reduce((sum, l) => sum + l.total_duration_ms, 0) || 1, [sorted]);

  if (layers.length === 0) {
    return (
      <div className="empty-inline">
        No layer timings were captured. Pass <span className="mono">profile_layers=True</span> to TorchTrace; forward
        hooks are skipped for TorchScript modules.
      </div>
    );
  }

  return (
    <div className="table-scroll table-scroll-tall">
      <table className="data-table operator-table">
        <thead>
          <tr>
            <th className="align-left">#</th>
            <th className="align-left">Module</th>
            <th className="align-left">Type</th>
            <th>Calls</th>
            <th>Total (ms)</th>
            <th>Mean (ms)</th>
            <th>Max (ms)</th>
            <th>Share</th>
            <th className="align-left">Shapes in → out</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((layer, index) => {
            const share = (layer.total_duration_ms / total) * 100;
            return (
              <tr key={`${layer.module_name}-${layer.module_type}`}>
                <td className="align-left mono muted">{String(index + 1).padStart(2, "0")}</td>
                <td className="align-left mono op-name">{layer.module_name}</td>
                <td className="align-left">
                  <span className="type-chip mono">{layer.module_type}</span>
                </td>
                <td className="num mono">{layer.call_count}</td>
                <td className="num mono strong">{fmtNum(layer.total_duration_ms, 3)}</td>
                <td className="num mono">{fmtNum(layer.mean_duration_ms, 3)}</td>
                <td className="num mono">{fmtNum(layer.max_duration_ms, 3)}</td>
                <td className="num">
                  <span className="share-cell">
                    <span className="share-track">
                      <span
                        className="share-fill"
                        style={{ width: `${Math.min(100, share)}%`, background: PALETTE.blue }}
                      />
                    </span>
                    <span className="mono">{share.toFixed(1)}%</span>
                  </span>
                </td>
                <td className="align-left mono shapes-cell">
                  {formatShapes(layer.input_shapes)} → {formatShapes(layer.output_shapes)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function TracingView({ profiles, traces, selectedProfileId, onSelectProfile, focusTraceId }: Props) {
  const selectedProfile: ProfileItem | null =
    profiles.find((p) => p.id === selectedProfileId) ?? profiles[0] ?? null;
  const profile: ProfileResult | null = selectedProfile?.data ?? null;

  const [tableTab, setTableTab] = useState<TableTab>("operators");
  const [search, setSearch] = useState("");
  const [traceOverrideId, setTraceOverrideId] = useState<string>("auto");

  useEffect(() => {
    setTableTab("operators");
    setSearch("");
    setTraceOverrideId("auto");
  }, [selectedProfile?.id]);

  useEffect(() => {
    if (focusTraceId && traces.some((trace) => trace.id === focusTraceId)) {
      setTraceOverrideId(focusTraceId);
    }
  }, [focusTraceId, traces]);

  const linkedTrace = useMemo(() => {
    if (!profile || !selectedProfile) return null;
    if (traceOverrideId !== "auto") {
      return traces.find((t) => t.id === traceOverrideId) ?? null;
    }
    return findTraceForProfile(profile, selectedProfile.name, traces) ?? null;
  }, [profile, selectedProfile, traces, traceOverrideId]);

  const activeMetric = useMemo(() => {
    if (!profile) return "cpu_self_us" as const;
    const cudaSum = profile.operators.reduce((sum, op) => sum + op.cuda_self_us + op.cuda_total_us, 0);
    return profile.cuda_enabled && cudaSum > 0 ? ("cuda_self_us" as const) : ("cpu_self_us" as const);
  }, [profile]);

  if (!selectedProfile || !profile) {
    const standaloneTrace =
      (traceOverrideId !== "auto" ? traces.find((t) => t.id === traceOverrideId) : undefined) ??
      (focusTraceId ? traces.find((t) => t.id === focusTraceId) : undefined) ??
      traces[0] ??
      null;
    if (standaloneTrace) {
      const spanCount = standaloneTrace.data.traceEvents.filter((event) => event.ph === "X").length;
      return (
        <div className="view">
          <PageHeader
            eyebrow="Workbench · Tracing"
            title="Tracing"
            description="Inspecting a standalone Chrome Trace timeline. Import a ProfileResult JSON to unlock operator and layer summaries."
          >
            {traces.length > 1 && (
              <Select
                id="standalone-trace-select"
                label="Chrome trace"
                value={standaloneTrace.id}
                onChange={setTraceOverrideId}
                options={traces.map((t) => ({ value: t.id, label: t.name }))}
                minWidth={280}
              />
            )}
          </PageHeader>
          <Panel
            className="panel-timeline"
            eyebrow={`Timeline · ${spanCount} spans`}
            title="Chrome trace timeline"
            actions={<Chip label="File" value={standaloneTrace.name} tone="good" />}
          >
            <TraceTimeline trace={standaloneTrace.data} fileName={standaloneTrace.name} />
          </Panel>
        </div>
      );
    }
    return (
      <div className="view">
        <PageHeader
          eyebrow="Workbench · Tracing"
          title="Tracing"
          description="Read TorchTrace profiles: what ran, how long it took, and where time concentrates."
        />
        <Panel>
          <EmptyState icon={<Waves size={22} />} title="No TorchTrace profile loaded">
            Import a <span className="mono">ProfileResult</span> JSON saved by{" "}
            <span className="mono">profiler.result.save_json(...)</span> to explore operator hotspots, layer timing, and
            bottlenecks.
          </EmptyState>
        </Panel>
      </div>
    );
  }

  const activeValue = (op: OperatorStats) => (activeMetric === "cuda_self_us" ? op.cuda_self_us : op.cpu_self_us);
  const sortedByActive = [...profile.operators].sort((a, b) => activeValue(b) - activeValue(a));
  const totalActive = sortedByActive.reduce((sum, op) => sum + activeValue(op), 0) || 1;
  const topOps = sortedByActive.filter((op) => activeValue(op) > 0).slice(0, 8);
  const topOp = topOps[0] ?? null;
  const totalCalls = profile.operators.reduce((sum, op) => sum + op.call_count, 0);
  const mem = profile.memory;
  const env = profile.environment;
  const traceSpanCount = linkedTrace
    ? linkedTrace.data.traceEvents.filter((event) => event.ph === "X").length
    : 0;

  const profileOptions = profiles.map((item) => ({
    value: item.id,
    label: `${item.name.replace(/\.json$/, "")} · ${item.data.duration_ms.toFixed(0)} ms · ${item.data.operators.length} ops`,
  }));

  const traceOptions = [
    { value: "auto", label: linkedTrace ? `Auto · ${linkedTrace.name}` : "Auto · none linked" },
    ...traces.map((t) => ({ value: t.id, label: t.name })),
  ];

  return (
    <div className="view">
      <PageHeader
        eyebrow="Workbench · Tracing"
        title="Tracing"
        description="Read TorchTrace profiles: what ran, how long it took, and where time concentrates. The timeline renders the linked Chrome trace down to single operators."
      >
        <Select
          id="profile-select"
          label="TorchTrace profile"
          value={selectedProfile.id}
          onChange={onSelectProfile}
          options={profileOptions}
          minWidth={320}
        />
      </PageHeader>

      <div className="profile-meta-row">
        <span className="profile-meta-id mono">
          <span className="led-dot" aria-hidden="true" />
          PROFILE {shortId(basename(selectedProfile.name), 28)}
        </span>
        <Chip label="Captured" value={fmtTimestamp(profile.timestamp)} />
        <Chip label="Activities" value={profile.activities.join(" + ") || "cpu"} tone="blue" />
        <Chip label="CUDA" value={profile.cuda_enabled ? "enabled" : "unavailable"} tone={profile.cuda_enabled ? "good" : "neutral"} />
        {profile.trace_path && (
          <Chip label="Trace" value={basename(profile.trace_path)} tone={linkedTrace ? "good" : "warn"} />
        )}
      </div>

      <div className="readout-strip readout-strip-5">
        <Readout
          label="Profile duration"
          value={fmtNum(profile.duration_ms, 2)}
          unit="ms"
          sub="wall time captured by torch.profiler"
          accent={PALETTE.signal}
        />
        <Readout
          label="Operators captured"
          value={String(profile.operators.length)}
          unit="ops"
          sub={`${totalCalls.toLocaleString()} total invocations`}
          accent={PALETTE.blue}
        />
        <Readout
          label="Layers instrumented"
          value={String(profile.layers.length)}
          sub="timed with forward hooks"
          accent={PALETTE.amber}
        />
        <Readout
          label="Top hotspot"
          value={
            topOp ? (
              <span className="readout-op">{topOp.name.replace(/^aten::/, "")}</span>
            ) : (
              "—"
            )
          }
          sub={
            topOp
              ? `${fmtNum(activeValue(topOp) / 1000, 3)} ms ${activeMetric === "cuda_self_us" ? "CUDA" : "CPU"} self · ${((activeValue(topOp) / totalActive) * 100).toFixed(1)}% of self time`
              : "No operator samples"
          }
          accent={PALETTE.green}
        />
        <Readout
          label="Peak process RSS"
          value={fmtNum(mem.peak_process_rss_mb, 1)}
          unit="MB"
          sub={mem.cuda_available ? `CUDA peak ${fmtNum(mem.cuda_peak_allocated_mb, 1)} MB` : "CPU-only capture"}
          accent={PALETTE.violet}
        />
      </div>

      <Panel
        className="panel-timeline"
        eyebrow={`Timeline · ${traceSpanCount} spans`}
        title="Chrome trace timeline"
        actions={
          <div className="timeline-head-controls">
            {traces.length > 1 && (
              <Select label="" value={traceOverrideId} onChange={setTraceOverrideId} options={traceOptions} minWidth={190} />
            )}
            {linkedTrace && <Chip label="File" value={linkedTrace.name} tone="good" />}
          </div>
        }
      >
        {linkedTrace ? (
          <TraceTimeline trace={linkedTrace.data} fileName={linkedTrace.name} />
        ) : (
          <EmptyState
            icon={<Timer size={22} />}
            title="No Chrome trace linked to this profile"
            action={
              traces.length > 0 ? (
                <Select
                  label="Pick trace"
                  value={traceOverrideId === "auto" ? "" : traceOverrideId}
                  onChange={setTraceOverrideId}
                  options={[
                    { value: "", label: "Choose a trace file…" },
                    ...traces.map((t) => ({ value: t.id, label: t.name })),
                  ]}
                />
              ) : undefined
            }
          >
            {profile.trace_path ? (
              <>
                The profile references <span className="mono">{profile.trace_path}</span>, but no trace with that file
                name is loaded. Import it to view the operator timeline.
              </>
            ) : (
              <>
                This profile was captured without a Chrome trace. Re-run with{" "}
                <span className="mono">TorchTrace(..., trace_output_path="trace.json")</span> and import the resulting
                JSON.
              </>
            )}
          </EmptyState>
        )}
      </Panel>

      <div className="grid grid-12">
        <Panel
          className="col-5"
          eyebrow="Bottleneck heuristics"
          title="Findings"
          actions={<span className="panel-hint mono">{profile.bottlenecks.length} NOTES</span>}
        >
          {profile.bottlenecks.length > 0 ? (
            <ol className="finding-list">
              {profile.bottlenecks.map((note, index) => {
                const kind = findingKind(note);
                return (
                  <li key={index} className={`finding finding-${kind.tone}`}>
                    <span className="finding-index mono">{String(index + 1).padStart(2, "0")}</span>
                    <span className="finding-icon" aria-hidden="true">
                      {kind.icon}
                    </span>
                    <div className="finding-body">
                      <div className="finding-kind mono">{kind.label}</div>
                      <p>{note}</p>
                    </div>
                  </li>
                );
              })}
            </ol>
          ) : (
            <div className="empty-inline">No bottleneck heuristics fired for this capture.</div>
          )}
          <div className="panel-footnote panel-footnote-warn">
            <span className="mono">CAVEAT</span> {profile.hook_overhead_note}
          </div>
        </Panel>

        <Panel
          className="col-7"
          eyebrow="Self-time ranking"
          title="Top operators"
          actions={
            <ChannelLegend
              items={[
                {
                  label: activeMetric === "cuda_self_us" ? "CUDA self time" : "CPU self time",
                  color: PALETTE.signal,
                },
                { label: "Share of total self time", color: PALETTE.ruleStrong },
              ]}
            />
          }
        >
          <HBarList
            items={topOps.map((op, index) => ({
              label: op.name,
              value: activeValue(op),
              display: `${fmtNum(activeValue(op) / 1000, 3)} ms`,
              sublabel: `calls=${op.call_count} · total ${fmtNum((activeMetric === "cuda_self_us" ? op.cuda_total_us : op.cpu_total_us) / 1000, 3)} ms`,
              meta: `${((activeValue(op) / totalActive) * 100).toFixed(1)}%`,
              color: CHANNEL_COLORS[index % 4],
            }))}
            max={activeValue(topOps[0] ?? ({ cpu_self_us: 1, cuda_self_us: 1 } as OperatorStats)) || 1}
          />
          <div className="panel-footnote">
            <span className="mono">METHOD</span> Self time excludes time attributed to child operators called inside each
            op. Values are µs in the source JSON, shown here in ms.
          </div>
        </Panel>

        <Panel
          className="col-12"
          eyebrow="Captured detail"
          title="Operators and layers"
          actions={
            <Segmented<TableTab>
              ariaLabel="Trace detail table"
              value={tableTab}
              onChange={setTableTab}
              options={[
                { value: "operators", label: "Operators", count: profile.operators.length, icon: <Binary size={13} /> },
                { value: "layers", label: "Layers", count: profile.layers.length, icon: <Layers size={13} /> },
              ]}
            />
          }
          flush
        >
          {tableTab === "operators" ? (
            <OperatorsTab operators={profile.operators} cudaEnabled={profile.cuda_enabled} search={search} onSearch={setSearch} />
          ) : (
            <LayersTab layers={profile.layers} />
          )}
        </Panel>

        <Panel className="col-12" eyebrow="Capture context" title="Memory snapshot and host environment">
          <div className="context-grid">
            <dl className="spec-list spec-list-compact">
              <div className="spec-row">
                <dt className="mono">Process RSS</dt>
                <dd className="mono">
                  {fmtNum(mem.process_rss_mb, 1)} MB current · {fmtNum(mem.peak_process_rss_mb, 1)} MB peak
                </dd>
              </div>
              <div className="spec-row">
                <dt className="mono">System memory</dt>
                <dd className="mono">
                  {fmtNum(mem.system_memory_available_mb, 0)} MB free / {fmtNum(mem.system_memory_total_mb, 0)} MB total
                </dd>
              </div>
              <div className="spec-row">
                <dt className="mono">CUDA memory</dt>
                <dd className="mono">
                  {mem.cuda_available
                    ? `${fmtNum(mem.cuda_allocated_mb, 1)} MB alloc · ${fmtNum(mem.cuda_reserved_mb, 1)} MB reserved`
                    : "unavailable (CPU-only host)"}
                </dd>
              </div>
              <div className="spec-row">
                <dt className="mono">System samples</dt>
                <dd className="mono">{profile.system_samples.length} recorded during capture</dd>
              </div>
            </dl>
            <dl className="spec-list spec-list-compact">
              <div className="spec-row">
                <dt className="mono">InferBench</dt>
                <dd className="mono">{env.library_version}</dd>
              </div>
              <div className="spec-row">
                <dt className="mono">Python / PyTorch</dt>
                <dd className="mono">
                  {env.python_version} · torch {env.torch_version ?? "—"}
                </dd>
              </div>
              <div className="spec-row">
                <dt className="mono">Platform</dt>
                <dd className="mono">
                  {env.os} · {env.cpu_info} · {env.cpu_count_logical} cores
                </dd>
              </div>
              <div className="spec-row">
                <dt className="mono">CUDA toolkit</dt>
                <dd className="mono">{env.cuda_version ?? "—"}</dd>
              </div>
            </dl>
          </div>
          <details className="raw-details">
            <summary>
              <span className="mono">RAW PROFILE RESULT</span>
              <ListFilter size={13} />
              <ChevronDown size={13} className="details-chevron" />
            </summary>
            <pre>{JSON.stringify({ ...profile, operators: `${profile.operators.length} operators`, layers: `${profile.layers.length} layers` }, null, 2)}</pre>
          </details>
        </Panel>
      </div>
    </div>
  );
}
