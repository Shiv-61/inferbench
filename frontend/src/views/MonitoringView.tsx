import { useMemo } from "react";
import { Activity, Cpu, MonitorDot } from "lucide-react";
import type { TelemetrySource } from "../types";
import { samplesWithElapsed } from "../utils/data";
import { fmtNum, fmtTimestamp, fmtClock } from "../utils/format";
import { PALETTE } from "../utils/palette";
import { LineChart } from "../components/charts";
import { ChannelLegend, EmptyState, PageHeader, Panel, Readout, Select } from "../components/ui";

function Meter({
  label,
  valueText,
  ratio,
  color,
  hint,
}: {
  label: string;
  valueText: string;
  ratio: number;
  color: string;
  hint?: string;
}) {
  return (
    <div className="meter">
      <div className="meter-head">
        <span className="meter-label">{label}</span>
        <span className="meter-value mono">{valueText}</span>
      </div>
      <div className="meter-track">
        <div
          className="meter-fill"
          style={{ width: `${Math.min(100, Math.max(0, ratio * 100))}%`, background: color }}
        />
      </div>
      {hint && <div className="meter-hint">{hint}</div>}
    </div>
  );
}

function EnvironmentSpec({ source }: { source: TelemetrySource }) {
  const env = source.environment;
  const rows: Array<[string, string]> = [
    ["InferBench", env.library_version || "—"],
    ["Python", `${env.python_version || "—"} · ${env.python_implementation || "CPython"}`],
    ["PyTorch", env.torch_version || "—"],
    ["Platform", env.os || env.platform || "—"],
    ["CPU", `${env.cpu_info || "—"} · ${env.cpu_count_logical} logical cores`],
    ["CUDA", env.cuda_available ? `available (${env.cuda_version || "unknown"})` : `unavailable${env.cuda_version ? ` · toolkit ${env.cuda_version}` : ""}`],
    ["GPU", env.gpu_model ? `${env.gpu_model} ×${env.gpu_count}` : "None detected"],
  ];
  return (
    <dl className="spec-list">
      {rows.map(([label, value]) => (
        <div key={label} className="spec-row">
          <dt className="mono">{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function MonitoringView({
  sources,
  selectedId,
  onSelect,
}: {
  sources: TelemetrySource[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const selected = sources.find((s) => s.id === selectedId) ?? sources[0] ?? null;
  const samples = useMemo(
    () => (selected ? samplesWithElapsed(selected.samples) : []),
    [selected],
  );

  if (!selected) {
    return (
      <div className="view">
        <PageHeader
          eyebrow="Workbench · Monitoring"
          title="Host under load"
          description="Resource telemetry captured while a benchmark or TorchTrace session ran."
        />
        <Panel>
          <EmptyState icon={<MonitorDot size={22} />} title="No telemetry-bearing captures loaded">
            Import a benchmark run or TorchTrace profile JSON that includes system samples to inspect CPU
            and memory telemetry.
          </EmptyState>
        </Panel>
      </div>
    );
  }

  const mem = selected.memory;
  const env = selected.environment;
  const lastSample = samples[samples.length - 1];
  const spanSeconds = samples.length > 1 ? samples[samples.length - 1].elapsed : 0;
  const peakProcessCpu = samples.length ? Math.max(...samples.map((s) => s.process_cpu_percent)) : null;
  const peakSystemCpu = samples.length ? Math.max(...samples.map((s) => s.system_cpu_percent)) : null;
  const peakSampleRss = samples.length ? Math.max(...samples.map((s) => s.process_rss_mb)) : 0;
  const peakRss = Math.max(mem.peak_process_rss_mb, peakSampleRss);
  const minRss = samples.length ? Math.min(...samples.map((s) => s.process_rss_mb)) : mem.process_rss_mb;
  const hostTotal = mem.system_memory_total_mb > 0 ? mem.system_memory_total_mb : null;
  const hostAvailable = mem.system_memory_available_mb >= 0 ? mem.system_memory_available_mb : null;
  const hostUsed = hostTotal !== null && hostAvailable !== null ? Math.max(0, hostTotal - hostAvailable) : null;
  const hostUsedPct = hostTotal && hostUsed !== null ? (hostUsed / hostTotal) * 100 : null;
  const rssShare = hostTotal ? (peakRss / hostTotal) * 100 : null;
  const intervals = samples
    .slice(1)
    .map((s, i) => s.elapsed - samples[i].elapsed)
    .filter((v) => v > 0);
  const medianInterval = intervals.length
    ? [...intervals].sort((a, b) => a - b)[Math.floor(intervals.length / 2)]
    : null;

  const cpuPointsProcess = samples.map((s) => ({ x: s.elapsed, y: s.process_cpu_percent }));
  const cpuPointsSystem = samples.map((s) => ({ x: s.elapsed, y: s.system_cpu_percent }));
  const rssPoints = samples.map((s) => ({ x: s.elapsed, y: s.process_rss_mb }));
  const maxCpuSample = Math.max(peakProcessCpu ?? 0, peakSystemCpu ?? 0);
  const cpuMax = Math.max(100, Math.ceil((maxCpuSample + 5) / 10) * 10);
  const cpuTicks = cpuMax === 100 ? [0, 20, 40, 60, 80, 100] : [0, Math.round(cpuMax / 4), Math.round(cpuMax / 2), Math.round((cpuMax * 3) / 4), cpuMax];
  const rssPad = Math.max((Math.max(peakRss, 1) - minRss) * 0.2, 3);
  const rssDomain: [number, number] = [Math.max(0, Math.floor(minRss - rssPad)), Math.ceil(peakRss + rssPad)];
  const xMax = spanSeconds > 0 ? spanSeconds * 1.03 : 1;

  const sourceOptions = sources.map((source) => ({
    value: source.id,
    label: `${source.label} · ${source.samples.length} samples`,
  }));

  const gpuStats = selected.gpuStats ?? [];
  const cudaAvailable = mem.cuda_available || env.cuda_available || gpuStats.length > 0;

  return (
    <div className="view">
      <PageHeader
        eyebrow="Workbench · Monitoring"
        title="Host under load"
        description={
          <>
            Resource telemetry recorded while the workload ran. Sampled at{" "}
            <span className="mono">{medianInterval ? `${medianInterval.toFixed(2)} s` : "single point"}</span> —
            read the trend, not isolated spikes.
          </>
        }
      >
        <Select
          id="telemetry-source"
          label="Telemetry source"
          value={selected.id}
          onChange={onSelect}
          options={sourceOptions}
          minWidth={300}
        />
      </PageHeader>

      <div className="readout-strip readout-strip-5">
        <Readout
          label="Peak process RSS"
          value={fmtNum(peakRss, 1)}
          unit="MB"
          sub={`Latest ${fmtNum(lastSample?.process_rss_mb ?? mem.process_rss_mb, 1)} MB${rssShare !== null ? ` · ${rssShare.toFixed(1)}% of host` : ""}`}
          accent={PALETTE.signal}
        />
        <Readout
          label="Peak process CPU"
          value={peakProcessCpu !== null ? fmtNum(peakProcessCpu, 1) : "—"}
          unit={peakProcessCpu !== null ? "%" : undefined}
          sub={`${samples.length} samples across ${spanSeconds.toFixed(2)} s`}
          accent={PALETTE.blue}
        />
        <Readout
          label="Host memory used"
          value={hostUsed !== null ? fmtNum(hostUsed / 1024, 2) : "—"}
          unit={hostUsed !== null ? "GB" : undefined}
          sub={
            hostUsedPct !== null && hostTotal !== null
              ? `${hostUsedPct.toFixed(1)}% of ${fmtNum(hostTotal / 1024, 2)} GB total`
              : "Host memory not reported"
          }
          accent={PALETTE.amber}
        />
        <Readout
          label="CUDA device"
          value={cudaAvailable ? fmtNum(mem.cuda_peak_allocated_mb, 0) : "None"}
          unit={cudaAvailable ? "MB peak" : undefined}
          sub={
            cudaAvailable
              ? `${fmtNum(mem.cuda_peak_reserved_mb, 0)} MB reserved peak`
              : "CPU-only capture · no device telemetry"
          }
          accent={cudaAvailable ? PALETTE.green : PALETTE.ruleStrong}
        />
        <Readout
          label="Capture"
          value={<span className="readout-time">{fmtClock(selected.timestamp)}</span>}
          sub={`${fmtTimestamp(selected.timestamp)}`}
          className="readout-wide-sub"
        />
      </div>

      <div className="grid grid-12">
        <Panel
          className="col-7"
          eyebrow="Channel record · CPU"
          title="Process vs system utilisation"
          actions={
            <ChannelLegend
              items={[
                { channel: "CH A", label: "Process CPU", color: PALETTE.signal },
                { channel: "CH B", label: "System CPU", color: PALETTE.blue },
              ]}
            />
          }
        >
          <LineChart
            series={[
              { label: "Process CPU", color: PALETTE.signal, points: cpuPointsProcess, step: true, dots: true },
              { label: "System CPU", color: PALETTE.blue, points: cpuPointsSystem, step: true, dots: true },
            ]}
            height={262}
            xDomain={[0, xMax]}
            yDomain={[0, cpuMax]}
            yTicks={cpuTicks}
            xLabel="Elapsed time (s)"
            yLabel="CPU utilisation (%)"
            xFormat={(v) => (v < 1 && spanSeconds < 2 ? v.toFixed(2) : v.toFixed(1))}
            yFormat={(v) => `${v.toFixed(0)}%`}
            tooltipTitle={(x) => `t + ${x.toFixed(2)} s`}
            tooltipRows={(matches) => (
              <>
                {matches.map(({ series: s, point }) => (
                  <div key={s.label} className="chart-tooltip-row">
                    <span className="chart-tooltip-key">
                      <i style={{ background: s.color }} />
                      {s.label}
                    </span>
                    <span className="mono">{point.y.toFixed(1)}%</span>
                  </div>
                ))}
              </>
            )}
            emptyMessage="No CPU utilisation samples recorded for this capture"
          />
          <div className="panel-footnote">
            <span className="mono">PEAKS</span>{" "}
            {peakProcessCpu !== null && peakSystemCpu !== null
              ? `Process ${peakProcessCpu.toFixed(1)}% · System ${peakSystemCpu.toFixed(1)}% · Window ${spanSeconds.toFixed(2)} s`
              : "No CPU samples captured"}
          </div>
        </Panel>

        <Panel
          className="col-5"
          eyebrow="Memory snapshot"
          title="Process vs host envelope"
        >
          <div className="meter-stack">
            <Meter
              label="Process RSS (peak) vs host RAM"
              valueText={`${fmtNum(peakRss, 1)} MB${rssShare !== null ? ` · ${rssShare.toFixed(1)}%` : ""}`}
              ratio={hostTotal ? peakRss / hostTotal : 0}
              color={PALETTE.signal}
              hint={`Current ${fmtNum(mem.process_rss_mb, 1)} MB · peak ${fmtNum(mem.peak_process_rss_mb, 1)} MB`}
            />
            <Meter
              label="Host memory in use"
              valueText={
                hostUsed !== null && hostTotal !== null
                  ? `${fmtNum(hostUsed, 0)} / ${fmtNum(hostTotal, 0)} MB`
                  : "—"
              }
              ratio={hostUsed !== null && hostTotal ? hostUsed / hostTotal : 0}
              color={PALETTE.blue}
              hint={
                hostAvailable !== null && hostUsedPct !== null
                  ? `${fmtNum(hostAvailable, 0)} MB available · ${hostUsedPct.toFixed(1)}% used`
                  : "Host memory telemetry unavailable"
              }
            />
          </div>

          <div className={`cuda-block ${cudaAvailable ? "" : "is-unavailable"}`}>
            <div className="cuda-block-head">
              <span className="mono cuda-title">
                <Cpu size={13} aria-hidden="true" /> CUDA memory
              </span>
              <span className={`chip chip-${cudaAvailable ? "good" : "neutral"}`}>
                {cudaAvailable ? "Device present" : "Unavailable"}
              </span>
            </div>
            {cudaAvailable ? (
              <div className="meter-stack meter-stack-tight">
                <Meter
                  label="Allocated (peak)"
                  valueText={`${fmtNum(mem.cuda_allocated_mb, 1)} → ${fmtNum(mem.cuda_peak_allocated_mb, 1)} MB`}
                  ratio={mem.cuda_peak_allocated_mb / Math.max(mem.cuda_peak_reserved_mb, mem.cuda_peak_allocated_mb, 1)}
                  color={PALETTE.green}
                />
                <Meter
                  label="Reserved (peak)"
                  valueText={`${fmtNum(mem.cuda_reserved_mb, 1)} → ${fmtNum(mem.cuda_peak_reserved_mb, 1)} MB`}
                  ratio={mem.cuda_peak_reserved_mb / Math.max(mem.cuda_peak_reserved_mb, 1)}
                  color={PALETTE.violet}
                />
              </div>
            ) : (
              <p>
                No CUDA device was visible during capture. CUDA allocated and reserved counters are reported
                as zero and excluded from the envelope.
              </p>
            )}
          </div>
        </Panel>

        <Panel
          className="col-7"
          eyebrow="Channel record · Memory"
          title="Process RSS over wall time"
          actions={
            <ChannelLegend
              items={[{ channel: "CH C", label: "Process RSS (MB)", color: PALETTE.green }]}
            />
          }
        >
          <LineChart
            series={[
              {
                label: "Process RSS",
                color: PALETTE.green,
                points: rssPoints,
                area: true,
                dots: true,
              },
            ]}
            height={236}
            showArea
            xDomain={[0, xMax]}
            yDomain={rssDomain}
            xLabel="Elapsed time (s)"
            yLabel="Resident set size (MB)"
            xFormat={(v) => (v < 1 && spanSeconds < 2 ? v.toFixed(2) : v.toFixed(1))}
            yFormat={(v) => `${v.toFixed(0)}`}
            tooltipTitle={(x) => `t + ${x.toFixed(2)} s`}
            tooltipRows={(matches) =>
              matches.map(({ series: s, point }) => (
                <div key={s.label} className="chart-tooltip-row">
                  <span className="chart-tooltip-key">
                    <i style={{ background: s.color }} />
                    {s.label}
                  </span>
                  <span className="mono">{point.y.toFixed(1)} MB</span>
                </div>
              ))
            }
            emptyMessage="No RSS samples recorded for this capture"
          />
          <div className="panel-footnote">
            <span className="mono">Δ OVER WINDOW</span>{" "}
            {samples.length > 1
              ? `${(samples[samples.length - 1].process_rss_mb - samples[0].process_rss_mb >= 0 ? "+" : "")}${(
                  samples[samples.length - 1].process_rss_mb - samples[0].process_rss_mb
                ).toFixed(1)} MB`
              : "—"}{" "}
            · low {fmtNum(minRss, 1)} MB · high {fmtNum(peakRss, 1)} MB
          </div>
        </Panel>

        <Panel className="col-5" eyebrow="Spec plate · Environment" title="What ran this capture">
          <EnvironmentSpec source={selected} />
          {selected.meta.length > 0 && (
            <div className="meta-chip-row">
              {selected.meta.slice(0, 4).map((m) => (
                <span className="meta-pill" key={m.label}>
                  <span className="mono">{m.label}</span> {m.value}
                </span>
              ))}
            </div>
          )}
        </Panel>
      </div>

      {gpuStats.length > 0 && (
        <Panel eyebrow="Device telemetry" title="GPU sampling" className="section-gap">
          <div className="gpu-grid">
            {gpuStats.map((gpu) => (
              <div className="gpu-card" key={`${gpu.device_index}-${gpu.timestamp}`}>
                <div className="gpu-card-head">
                  <span className="mono">GPU {gpu.device_index}</span>
                  <span className="gpu-name">{gpu.name}</span>
                </div>
                <dl className="gpu-specs">
                  <div>
                    <dt>Utilisation</dt>
                    <dd className="mono">{gpu.utilization_percent !== null ? `${gpu.utilization_percent.toFixed(1)}%` : "—"}</dd>
                  </div>
                  <div>
                    <dt>Memory</dt>
                    <dd className="mono">
                      {gpu.memory_used_mb !== null ? `${gpu.memory_used_mb.toFixed(0)}` : "—"} /{" "}
                      {gpu.memory_total_mb !== null ? `${gpu.memory_total_mb.toFixed(0)} MB` : "—"}
                    </dd>
                  </div>
                  <div>
                    <dt>Temperature</dt>
                    <dd className="mono">{gpu.temperature_celsius !== null ? `${gpu.temperature_celsius.toFixed(0)} °C` : "—"}</dd>
                  </div>
                  <div>
                    <dt>Power</dt>
                    <dd className="mono">{gpu.power_watts !== null ? `${gpu.power_watts.toFixed(0)} W` : "—"}</dd>
                  </div>
                </dl>
                <div className="gpu-note">{gpu.notes}</div>
              </div>
            ))}
          </div>
        </Panel>
      )}

      <div className="view-footnote">
        <Activity size={13} aria-hidden="true" />
        <span>
          System samples come from <span className="mono">BenchmarkResult.system_samples</span> and{" "}
          <span className="mono">ProfileResult.system_samples</span>. Enable capture with{" "}
          <span className="mono">collect_system_metrics=True</span> or{" "}
          <span className="mono">TorchTrace(track_system_metrics=True)</span>.
        </span>
      </div>
    </div>
  );
}
