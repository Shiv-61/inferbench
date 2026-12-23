import { useState } from "react";
import {
  ArrowRight,
  Cpu,
  Database,
  HardDrive,
  Pause,
  Play,
  Radio,
  RefreshCw,
  Server,
  Upload,
} from "lucide-react";
import type { DatasetItem, LiveTelemetryPayload, PipelineStage } from "../types";
import { samplesWithElapsed } from "../utils/data";
import { fmtBytes, fmtClock, fmtNum } from "../utils/format";
import { PALETTE } from "../utils/palette";
import { LineChart } from "../components/charts";
import { ChannelLegend, Chip, EmptyState, PageHeader, Panel, Readout } from "../components/ui";

interface PipelineViewProps {
  liveTelemetry: LiveTelemetryPayload | null;
  streamStatus: "connecting" | "live" | "paused" | "disconnected";
  paused: boolean;
  onTogglePause: () => void;
  onReconnect: () => void;
  datasets: DatasetItem[];
  onSelectItem: (item: DatasetItem) => void;
  onImport: () => void;
}

const STAGE_ICONS: Record<string, JSX.Element> = {
  os_probes: <Cpu size={16} />,
  inferbench_collectors: <Database size={16} />,
  transport: <Server size={16} />,
  dashboard_store: <Radio size={16} />,
};

export function PipelineView({
  liveTelemetry,
  streamStatus,
  paused,
  onTogglePause,
  onReconnect,
  datasets,
  onSelectItem,
  onImport,
}: PipelineViewProps) {
  const [selectedStageId, setSelectedStageId] = useState<string>("os_probes");

  const stages: PipelineStage[] = liveTelemetry?.pipeline?.stages ?? [];
  const activeStage = stages.find((s) => s.id === selectedStageId) ?? stages[0] ?? null;

  const samples = liveTelemetry ? samplesWithElapsed(liveTelemetry.system_samples) : [];
  const spanSeconds = samples.length > 1 ? samples[samples.length - 1].elapsed : 0;
  const xMax = spanSeconds > 0 ? spanSeconds * 1.03 : 1;

  const cpuProcessPts = samples.map((s) => ({ x: s.elapsed, y: s.process_cpu_percent }));
  const cpuSystemPts = samples.map((s) => ({ x: s.elapsed, y: s.system_cpu_percent }));
  const rssPts = samples.map((s) => ({ x: s.elapsed, y: s.process_rss_mb }));

  const peakCpu = samples.length
    ? Math.max(...samples.map((s) => Math.max(s.process_cpu_percent, s.system_cpu_percent)))
    : null;
  const cpuMax = peakCpu !== null ? Math.max(100, Math.ceil((peakCpu + 5) / 10) * 10) : 100;

  const minRss = samples.length ? Math.min(...samples.map((s) => s.process_rss_mb)) : 0;
  const maxRss = samples.length ? Math.max(...samples.map((s) => s.process_rss_mb)) : 0;
  const rssPad = Math.max((maxRss - minRss) * 0.2, 2);

  const stage4Payload = liveTelemetry
    ? {
        telemetry_source_id: `live:host:${liveTelemetry.pid}`,
        buffered_samples_in_store: liveTelemetry.system_samples.length,
        loaded_artifacts_count: datasets.length,
        artifact_breakdown: {
          runs: datasets.filter((d) => d.kind === "run").length,
          comparisons: datasets.filter((d) => d.kind === "comparison").length,
          profiles: datasets.filter((d) => d.kind === "profile").length,
          traces: datasets.filter((d) => d.kind === "trace").length,
        },
        latest_rendered_sample: liveTelemetry.latest_sample,
      }
    : null;

  const transportStage = stages.find((s) => s.id === "transport");
  const payloadBytes =
    transportStage && typeof transportStage.metrics.payload_bytes === "number"
      ? transportStage.metrics.payload_bytes
      : null;

  return (
    <div className="view">
      <PageHeader
        eyebrow="Workbench · Telemetry Data Flow"
        title="Metrics-to-Dashboard Pipeline"
        description={
          <>
            Live trace of real values moving from <span className="mono">psutil</span>,{" "}
            <span className="mono">torch.cuda</span>, and <span className="mono">pynvml</span> through{" "}
            <span className="mono">SystemMonitor</span> and <span className="mono">WorkbenchServer</span>{" "}
            into the portal store. No default or synthetic values are injected when offline.
          </>
        }
      >
        <div className="pipeline-controls">
          <Chip
            label="Stream"
            value={streamStatus.toUpperCase()}
            tone={
              streamStatus === "live"
                ? "good"
                : streamStatus === "paused" || streamStatus === "connecting"
                  ? "warn"
                  : "bad"
            }
          />
          {liveTelemetry && (
            <button type="button" className="btn btn-small" onClick={onTogglePause}>
              {paused ? <Play size={13} /> : <Pause size={13} />}
              {paused ? "Resume" : "Pause"}
            </button>
          )}
          <button type="button" className="btn btn-small" onClick={onReconnect}>
            <RefreshCw size={13} />
            Reconnect
          </button>
        </div>
      </PageHeader>

      {!liveTelemetry ? (
        <Panel
          eyebrow="Live Backend Status"
          title="No live InferBench telemetry stream connected"
          actions={
            <button type="button" className="btn btn-primary btn-small" onClick={onImport}>
              <Upload size={13} /> Import Real JSON
            </button>
          }
        >
          <EmptyState
            icon={<Server size={24} />}
            title="Start the InferBench telemetry server to stream real host metrics"
            action={
              <button type="button" className="btn btn-dark" onClick={onReconnect}>
                <RefreshCw size={14} /> Retry /api/telemetry/live
              </button>
            }
          >
            <p>
              Run <code>inferbench serve</code> in your project directory to expose real{" "}
              <code>psutil</code>, <code>torch.cuda</code>, <code>pynvml</code>, and disk artifacts from{" "}
              <code>benchmark_results/</code> and <code>profile_output/</code>, or drop real InferBench
              JSON exports onto this page.
            </p>
          </EmptyState>
        </Panel>
      ) : (
        <>
          <div className="readout-strip readout-strip-5">
            <Readout
              label="Stream sequence"
              value={`#${liveTelemetry.seq}`}
              sub={`Captured ${fmtClock(liveTelemetry.timestamp)} · PID ${liveTelemetry.pid}`}
              accent={PALETTE.signal}
            />
            <Readout
              label="Collector latency"
              value={fmtNum(liveTelemetry.collect_ms, 2)}
              unit="ms"
              sub={`Interval ${liveTelemetry.interval_seconds} s`}
              accent={PALETTE.blue}
            />
            <Readout
              label="Frame payload"
              value={payloadBytes !== null ? fmtBytes(payloadBytes) : "—"}
              sub="JSON bytes over SSE"
              accent={PALETTE.amber}
            />
            <Readout
              label="Live process RSS"
              value={fmtNum(liveTelemetry.latest_sample.process_rss_mb, 1)}
              unit="MB"
              sub={`Host free ${fmtNum(liveTelemetry.memory.system_memory_available_mb, 0)} MB`}
              accent={PALETTE.green}
            />
            <Readout
              label="Portal datasets"
              value={String(datasets.length)}
              sub={`${liveTelemetry.artifact_count} discovered on disk`}
              accent={PALETTE.violet}
            />
          </div>

          <Panel
            eyebrow="End-to-End Architecture Flow"
            title="How InferBench system metrics reach this portal"
            actions={<span className="panel-hint mono">CLICK A STAGE TO INSPECT LIVE PAYLOAD</span>}
          >
            <div className="pipeline-flow">
              {stages.map((stage, idx) => (
                <div key={stage.id} className="pipeline-step-wrap">
                  <button
                    type="button"
                    className={`pipeline-node ${activeStage?.id === stage.id ? "is-selected" : ""}`}
                    onClick={() => setSelectedStageId(stage.id)}
                  >
                    <div className="pipeline-node-head">
                      <span className="pipeline-step-num mono">0{stage.order}</span>
                      <span className="pipeline-node-icon">{STAGE_ICONS[stage.id]}</span>
                      <span className="pipeline-live-dot" aria-hidden="true" />
                    </div>
                    <div className="pipeline-node-title">{stage.title}</div>
                    <div className="pipeline-node-src mono">{stage.source}</div>
                    <div className="pipeline-node-summary">{stage.summary}</div>
                  </button>
                  {idx < stages.length - 1 && (
                    <div className="pipeline-arrow" aria-hidden="true">
                      <ArrowRight size={18} />
                    </div>
                  )}
                </div>
              ))}
            </div>

            {activeStage && (
              <div className="pipeline-inspector">
                <div className="pipeline-inspector-head">
                  <div>
                    <span className="mono pipeline-step-badge">STAGE 0{activeStage.order}</span>
                    <strong>{activeStage.title}</strong>
                    <span className="muted mono"> — {activeStage.source}</span>
                  </div>
                  <span className="mono muted">SEQ #{liveTelemetry.seq}</span>
                </div>
                <pre className="pipeline-json">
                  {JSON.stringify(
                    activeStage.id === "dashboard_store" ? stage4Payload : activeStage.metrics,
                    null,
                    2,
                  )}
                </pre>
              </div>
            )}
          </Panel>

          <div className="grid grid-12">
            <Panel
              className="col-6"
              eyebrow="Live SSE Channel · CPU"
              title="Real-time Process vs System CPU"
              actions={
                <ChannelLegend
                  items={[
                    { channel: "CH A", label: "Process CPU %", color: PALETTE.signal },
                    { channel: "CH B", label: "System CPU %", color: PALETTE.blue },
                  ]}
                />
              }
            >
              <LineChart
                series={[
                  { label: "Process CPU", color: PALETTE.signal, points: cpuProcessPts, step: true, dots: true },
                  { label: "System CPU", color: PALETTE.blue, points: cpuSystemPts, step: true, dots: true },
                ]}
                height={230}
                xDomain={[0, xMax]}
                yDomain={[0, cpuMax]}
                xLabel="Buffered window (s)"
                yLabel="CPU (%)"
                yFormat={(v) => `${v.toFixed(0)}%`}
              />
            </Panel>

            <Panel
              className="col-6"
              eyebrow="Live SSE Channel · Memory"
              title="Real-time Process RSS (MB)"
              actions={
                <ChannelLegend
                  items={[{ channel: "CH C", label: "Process RSS (MB)", color: PALETTE.green }]}
                />
              }
            >
              <LineChart
                series={[
                  { label: "Process RSS", color: PALETTE.green, points: rssPts, area: true, dots: true },
                ]}
                height={230}
                showArea
                xDomain={[0, xMax]}
                yDomain={[Math.max(0, Math.floor(minRss - rssPad)), Math.ceil(maxRss + rssPad)]}
                xLabel="Buffered window (s)"
                yLabel="RSS (MB)"
                yFormat={(v) => v.toFixed(0)}
              />
            </Panel>
          </div>
        </>
      )}

      <Panel
        eyebrow="Ingested Real Artifacts"
        title={`Loaded runs, comparisons, profiles & traces (${datasets.length})`}
        actions={
          <button type="button" className="btn btn-small" onClick={onImport}>
            <Upload size={13} /> Import JSON
          </button>
        }
      >
        {datasets.length === 0 ? (
          <div className="empty-inline">
            No artifacts loaded yet. Run an InferBench benchmark or TorchTrace profile into{" "}
            <code>benchmark_results/</code> / <code>profile_output/</code> or import JSON files directly.
          </div>
        ) : (
          <div className="artifact-grid">
            {datasets.map((item) => (
              <button
                key={item.id}
                type="button"
                className="artifact-card"
                onClick={() => onSelectItem(item)}
              >
                <div className="artifact-card-head">
                  <span className={`lib-kind lib-kind-${item.kind} mono`}>
                    {item.kind[0].toUpperCase()}
                  </span>
                  <span className="artifact-name">{item.name}</span>
                  <Chip
                    label=""
                    value={item.source === "disk" ? "disk" : "imported"}
                    tone={item.source === "disk" ? "blue" : "neutral"}
                  />
                </div>
                {item.path && (
                  <div className="artifact-path mono">
                    <HardDrive size={11} aria-hidden="true" /> {item.path}
                  </div>
                )}
              </button>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}
