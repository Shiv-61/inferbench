import { useMemo, useState } from "react";
import { ArrowDownRight, ArrowRight, ArrowUpRight, BarChart3, ChevronDown, ChevronUp, FileJson, Gauge, Layers } from "lucide-react";
import type {
  BenchmarkComparisonData,
  BenchmarkResult,
  ComparisonPair,
  ComparisonRunSummary,
  DatasetItem,
  LatencySummary,
  RequestResult,
} from "../types";
import { fmtNum, fmtPct, fmtTimestamp, shortId } from "../utils/format";
import { PALETTE } from "../utils/palette";
import { BarChart, LineChart, ScatterChart } from "../components/charts";
import { ChannelLegend, Chip, EmptyState, PageHeader, Panel, Readout, Segmented, Select } from "../components/ui";

type RunItem = DatasetItem & { kind: "run" };
type ComparisonItem = DatasetItem & { kind: "comparison" };

export type BenchTab = "sweep" | "run";

interface Props {
  runs: RunItem[];
  comparisons: ComparisonItem[];
  selectedRunId: string | null;
  selectedComparisonId: string | null;
  onSelectRun: (id: string) => void;
  onSelectComparison: (id: string) => void;
  tab: BenchTab;
  onTabChange: (tab: BenchTab) => void;
  onInspectRunId: (runId: string) => void;
}

function stripRunId(label: string): string {
  return label.replace(/\s*\([0-9a-f]{6,}\)\s*$/i, "");
}

function InsightTile({
  label,
  value,
  unit,
  detail,
  color,
}: {
  label: string;
  value: string;
  unit: string;
  detail: string;
  color: string;
}) {
  return (
    <div className="insight-tile" style={{ borderTopColor: color }}>
      <div className="insight-label mono">{label}</div>
      <div className="insight-value mono">
        {value}
        <span>{unit}</span>
      </div>
      <div className="insight-detail mono">{detail}</div>
    </div>
  );
}

function SweepView({
  comparison,
  allRuns,
  onInspectRunId,
}: {
  comparison: ComparisonItem;
  allRuns: RunItem[];
  onInspectRunId: (runId: string) => void;
}) {
  const data: BenchmarkComparisonData = comparison.data;
  const runs = useMemo(
    () => [...data.runs].sort((a, b) => a.concurrency - b.concurrency),
    [data.runs],
  );

  const best = useMemo(() => {
    if (runs.length === 0) {
      return { mean: 0, p50: 0, p95: 0, p99: 0, rps: 0, outTps: null, rss: 0 };
    }
    const nonNull = (vals: Array<number | null>) => vals.filter((v): v is number => v !== null);
    const min = (vals: Array<number | null>) => {
      const nums = nonNull(vals);
      return nums.length ? Math.min(...nums) : 0;
    };
    const max = (vals: Array<number | null>) => {
      const nums = nonNull(vals);
      return nums.length ? Math.max(...nums) : 0;
    };
    return {
      mean: min(runs.map((r) => r.mean_latency_ms)),
      p50: min(runs.map((r) => r.p50_latency_ms)),
      p95: min(runs.map((r) => r.p95_latency_ms)),
      p99: min(runs.map((r) => r.p99_latency_ms)),
      rps: max(runs.map((r) => r.requests_per_second)),
      outTps: nonNull(runs.map((r) => r.output_tokens_per_second)).length
        ? max(runs.map((r) => r.output_tokens_per_second))
        : null,
      rss: min(runs.map((r) => r.peak_process_rss_mb)),
    };
  }, [runs]);

  if (runs.length === 0) {
    return (
      <Panel>
        <EmptyState icon={<BarChart3 size={22} />} title="Comparison set has no runs">
          This comparison JSON contains an empty <span className="mono">runs</span> array.
        </EmptyState>
      </Panel>
    );
  }

  const lowestLatency = runs.reduce((a, b) => (a.mean_latency_ms <= b.mean_latency_ms ? a : b));
  const highestThroughput = runs.reduce((a, b) => (a.requests_per_second >= b.requests_per_second ? a : b));
  const bestTail = runs.reduce((a, b) => (a.p99_latency_ms <= b.p99_latency_ms ? a : b));

  const throughputData = runs.map((run) => ({
    label: `c=${run.concurrency}`,
    value: run.requests_per_second,
    display: run.requests_per_second.toFixed(2),
    sublabel: shortId(run.run_id),
    color: run === highestThroughput ? PALETTE.signal : PALETTE.blue,
    highlight: true,
  }));

  const latencySeries = [
    { key: "p50", label: "P50", color: PALETTE.blue, get: (r: ComparisonRunSummary) => r.p50_latency_ms },
    { key: "p95", label: "P95", color: PALETTE.amber, get: (r: ComparisonRunSummary) => r.p95_latency_ms },
    { key: "p99", label: "P99", color: PALETTE.signal, get: (r: ComparisonRunSummary) => r.p99_latency_ms },
    { key: "mean", label: "Mean", color: PALETTE.green, get: (r: ComparisonRunSummary) => r.mean_latency_ms, dashed: true },
  ].map((s) => ({
    label: s.label,
    color: s.color,
    dashed: s.dashed,
    dots: true,
    points: runs.map((run) => ({ x: run.concurrency, y: s.get(run) })),
  }));

  const runById = new Map(allRuns.map((item) => [item.data.run_id, item]));
  const concurrencyTicks = runs.map((r) => r.concurrency);

  const cellClass = (isBest: boolean) => (isBest ? "num is-best" : "num");

  return (
    <>
      <div className="insight-strip">
        <InsightTile
          label="Lowest mean latency"
          value={fmtNum(lowestLatency.mean_latency_ms, 2)}
          unit="ms"
          detail={`c=${lowestLatency.concurrency} · run ${shortId(lowestLatency.run_id)}`}
          color={PALETTE.blue}
        />
        <InsightTile
          label="Peak request throughput"
          value={fmtNum(highestThroughput.requests_per_second, 2)}
          unit="req/s"
          detail={`c=${highestThroughput.concurrency} · run ${shortId(highestThroughput.run_id)}`}
          color={PALETTE.signal}
        />
        <InsightTile
          label="Tightest tail latency"
          value={fmtNum(bestTail.p99_latency_ms, 1)}
          unit="ms P99"
          detail={`c=${bestTail.concurrency} · run ${shortId(bestTail.run_id)}`}
          color={PALETTE.green}
        />
        <div className="insight-tile insight-tile-note">
          <div className="insight-label mono">How to read this sweep</div>
          <p>
            Concurrency raises throughput until contention overtakes the gain. Compare each point on
            throughput <em>and</em> tail latency — the fastest serial run is rarely the best server
            configuration.
          </p>
        </div>
      </div>

      <div className="grid grid-12">
        <Panel
          className="col-6"
          eyebrow="Channel record · Throughput"
          title="Requests per second by concurrency"
          actions={<ChannelLegend items={[{ channel: "CH A", label: "Peak run", color: PALETTE.signal }, { label: "Runs", color: PALETTE.blue }]} />}
        >
          <BarChart
            data={throughputData}
            height={250}
            yLabel="Requests / second"
            xLabel="Concurrency level"
            formatValue={(v) => v.toFixed(1)}
          />
        </Panel>

        <Panel
          className="col-6"
          eyebrow="Channel record · Latency"
          title="Percentile latency across concurrency"
          actions={
            <ChannelLegend
              items={[
                { channel: "CH A", label: "P50", color: PALETTE.blue },
                { channel: "CH B", label: "P95", color: PALETTE.amber },
                { channel: "CH C", label: "P99", color: PALETTE.signal },
                { channel: "CH D", label: "Mean", color: PALETTE.green, dashed: true },
              ]}
            />
          }
        >
          <LineChart
            series={latencySeries}
            height={250}
            xDomain={[Math.min(...concurrencyTicks), Math.max(...concurrencyTicks)]}
            xTicks={concurrencyTicks}
            xLabel="Concurrency level"
            yLabel="Latency (ms)"
            xFormat={(v) => `c=${v}`}
            yFormat={(v) => `${v.toFixed(0)}`}
            tooltipTitle={(x) => `Concurrency ${x}`}
            tooltipRows={(matches) =>
              matches.map(({ series: s, point }) => (
                <div key={s.label} className="chart-tooltip-row">
                  <span className="chart-tooltip-key">
                    <i style={{ background: s.color }} />
                    {s.label}
                  </span>
                  <span className="mono">{point.y.toFixed(2)} ms</span>
                </div>
              ))
            }
          />
        </Panel>
      </div>

      <Panel
        eyebrow="Comparison matrix"
        title={`${runs.length} runs from ${comparison.name}`}
        actions={<Chip label="Source" value={comparison.source === "disk" ? "Disk artifact" : comparison.name} />}
        flush
      >
        <div className="table-scroll">
          <table className="data-table matrix-table">
            <thead>
              <tr>
                <th className="align-left">Run</th>
                <th>Conc</th>
                <th>Mean (ms)</th>
                <th>P50 (ms)</th>
                <th>P95 (ms)</th>
                <th>P99 (ms)</th>
                <th>RPS</th>
                <th>Output tok/s</th>
                <th>Peak RSS (MB)</th>
                <th className="align-right">Detail</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => {
                const loaded = runById.get(run.run_id);
                return (
                  <tr key={run.run_id}>
                    <td className="align-left">
                      <div className="run-cell-main">
                        {run.backend}:{run.model ?? "model"}
                      </div>
                      <div className="run-cell-sub mono">
                        {run.run_id} · {run.device}/{run.precision}
                      </div>
                    </td>
                    <td className="num mono">c={run.concurrency}</td>
                    <td className={cellClass(run.mean_latency_ms === best.mean)}>
                      {fmtNum(run.mean_latency_ms, 2)}
                    </td>
                    <td className={cellClass(run.p50_latency_ms === best.p50)}>
                      {fmtNum(run.p50_latency_ms, 2)}
                    </td>
                    <td className={cellClass(run.p95_latency_ms === best.p95)}>
                      {fmtNum(run.p95_latency_ms, 2)}
                    </td>
                    <td className={cellClass(run.p99_latency_ms === best.p99)}>
                      {fmtNum(run.p99_latency_ms, 2)}
                    </td>
                    <td className={cellClass(run.requests_per_second === best.rps)}>
                      {fmtNum(run.requests_per_second, 2)}
                    </td>
                    <td className={cellClass(run.output_tokens_per_second !== null && run.output_tokens_per_second === best.outTps)}>
                      {fmtNum(run.output_tokens_per_second, 2)}
                    </td>
                    <td className={cellClass(run.peak_process_rss_mb === best.rss)}>
                      {fmtNum(run.peak_process_rss_mb, 1)}
                    </td>
                    <td className="align-right">
                      {loaded ? (
                        <button type="button" className="btn-link" onClick={() => onInspectRunId(run.run_id)}>
                          Inspect →
                        </button>
                      ) : (
                        <span className="muted-dash">—</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="table-caption">
          Highlighted cells mark the best value in each column (lowest for latency and memory, highest for
          throughput). Run a full single-run export to unlock per-request inspection.
        </div>
      </Panel>

      {data.pairwise.length > 0 && (
        <div className="pairwise-section">
          <div className="section-heading">
            <div className="panel-eyebrow mono">Pairwise deltas · candidate vs baseline</div>
            <h2>Where the trade-offs are</h2>
          </div>
          <div className="pair-grid">
            {data.pairwise.map((pair, index) => (
              <PairCard key={`${pair.candidate_label}-${index}`} pair={pair} />
            ))}
          </div>
        </div>
      )}
    </>
  );
}

function PairCard({ pair }: { pair: ComparisonPair }) {
  const shownMetrics = [
    "Mean Latency",
    "P50 Latency",
    "P95 Latency",
    "P99 Latency",
    "Throughput",
    "Output Throughput",
    "Peak Process RSS",
  ];
  const deltas = shownMetrics
    .map((name) => pair.deltas.find((d) => d.metric === name))
    .filter((d): d is NonNullable<typeof d> => Boolean(d));

  return (
    <article className="pair-card">
      <header className="pair-head">
        <div>
          <div className="pair-eyebrow mono">Baseline → Candidate</div>
          <div className="pair-labels">
            <span className="pair-label">{stripRunId(pair.baseline_label)}</span>
            <ArrowRight size={14} aria-hidden="true" />
            <span className="pair-label pair-label-candidate">{stripRunId(pair.candidate_label)}</span>
          </div>
          <div className="pair-ids mono">
            {pair.baseline_label.match(/\(([^)]+)\)/)?.[1] ?? "baseline"} →{" "}
            {pair.candidate_label.match(/\(([^)]+)\)/)?.[1] ?? "candidate"}
          </div>
        </div>
      </header>

      <div className="delta-list">
        {deltas.map((delta) => {
          const available = delta.candidate_value !== null && delta.baseline_value !== null;
          const trend =
            delta.better_run === "candidate"
              ? "is-good"
              : delta.better_run === "baseline"
                ? "is-bad"
                : "is-neutral";
          const pct = delta.percent_change;
          const icon =
            pct === null || pct === 0 ? (
              <ArrowRight size={13} />
            ) : pct > 0 ? (
              <ArrowUpRight size={13} />
            ) : (
              <ArrowDownRight size={13} />
            );
          return (
            <div className="delta-row" key={delta.metric}>
              <span className="delta-metric">{delta.metric}</span>
              <span className="delta-values mono">
                <span>{fmtNum(delta.baseline_value, 2)}</span>
                <span className="delta-unit">{delta.unit}</span>
                <span className="delta-arrow">→</span>
                <span className="delta-candidate">{fmtNum(delta.candidate_value, 2)}</span>
              </span>
              <span className={`delta-pill mono ${trend}`} title={`Better run: ${delta.better_run}`}>
                {available ? (
                  <>
                    {icon}
                    {fmtPct(pct, 1, true)}
                  </>
                ) : (
                  "N/A"
                )}
              </span>
            </div>
          );
        })}
      </div>

      {pair.tradeoffs.length > 0 && (
        <div className="pair-notes">
          {pair.tradeoffs.map((note, i) => (
            <p key={i}>
              <span className="mono note-index">{String(i + 1).padStart(2, "0")}</span>
              {note}
            </p>
          ))}
        </div>
      )}
      {pair.equivalence_warnings.length > 0 && (
        <div className="pair-warnings">
          {pair.equivalence_warnings.map((warning, i) => (
            <p key={i}>
              <span className="mono">NOTE</span> {warning}
            </p>
          ))}
        </div>
      )}
    </article>
  );
}

type SortKey =
  | "index"
  | "success"
  | "e2e_latency_ms"
  | "model_latency_ms"
  | "queue_delay_ms"
  | "ttft_ms"
  | "tpot_ms"
  | "input_tokens"
  | "output_tokens";

function RequestSortTh({
  label,
  sortKey,
  sort,
  onSort,
  align = "right",
}: {
  label: string;
  sortKey: SortKey;
  sort: { key: SortKey; dir: "asc" | "desc" };
  onSort: (key: SortKey) => void;
  align?: "left" | "right";
}) {
  const active = sort.key === sortKey;
  return (
    <th
      className={align === "left" ? "align-left" : ""}
      aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}
    >
      <button type="button" className={`th-sort ${active ? "is-active" : ""}`} onClick={() => onSort(sortKey)}>
        {label}
        {active ? sort.dir === "asc" ? <ChevronUp size={12} /> : <ChevronDown size={12} /> : null}
      </button>
    </th>
  );
}

function RequestTable({ requests }: { requests: RequestResult[] }) {
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({ key: "index", dir: "asc" });

  const rows = useMemo(() => {
    const indexed = requests.map((request, index) => ({ request, index: index + 1 }));
    const value = (row: { request: RequestResult; index: number }): number => {
      switch (sort.key) {
        case "index":
          return row.index;
        case "success":
          return row.request.success ? 1 : 0;
        case "e2e_latency_ms":
          return row.request.e2e_latency_ms;
        case "model_latency_ms":
          return row.request.model_latency_ms ?? -1;
        case "queue_delay_ms":
          return row.request.queue_delay_ms;
        case "ttft_ms":
          return row.request.ttft_ms ?? -1;
        case "tpot_ms":
          return row.request.tpot_ms ?? -1;
        case "input_tokens":
          return row.request.input_tokens ?? -1;
        case "output_tokens":
          return row.request.output_tokens ?? -1;
      }
    };
    return [...indexed].sort((a, b) => {
      const diff = value(a) - value(b);
      return sort.dir === "asc" ? diff : -diff;
    });
  }, [requests, sort]);

  const onSort = (key: SortKey) => {
    setSort((cur) =>
      cur.key === key ? { key, dir: cur.dir === "asc" ? "desc" : "asc" } : { key, dir: key === "success" ? "asc" : "desc" },
    );
  };

  if (requests.length === 0) {
    return <div className="empty-inline">No per-request records in this run. Export with the JSON reporter to include them.</div>;
  }

  return (
    <div className="table-scroll table-scroll-tall">
      <table className="data-table request-table">
        <thead>
          <tr>
            <RequestSortTh label="#" sortKey="index" sort={sort} onSort={onSort} align="left" />
            <th className="align-left">Request</th>
            <RequestSortTh label="State" sortKey="success" sort={sort} onSort={onSort} />
            <RequestSortTh label="E2E (ms)" sortKey="e2e_latency_ms" sort={sort} onSort={onSort} />
            <RequestSortTh label="Model (ms)" sortKey="model_latency_ms" sort={sort} onSort={onSort} />
            <RequestSortTh label="Queue (ms)" sortKey="queue_delay_ms" sort={sort} onSort={onSort} />
            <RequestSortTh label="TTFT (ms)" sortKey="ttft_ms" sort={sort} onSort={onSort} />
            <RequestSortTh label="TPOT (ms)" sortKey="tpot_ms" sort={sort} onSort={onSort} />
            <RequestSortTh label="In tok" sortKey="input_tokens" sort={sort} onSort={onSort} />
            <RequestSortTh label="Out tok" sortKey="output_tokens" sort={sort} onSort={onSort} />
            <th className="align-left">Finish</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ request, index }) => (
            <tr key={request.request_id} className={request.success ? "" : "is-failed"}>
              <td className="align-left mono muted">{index}</td>
              <td className="align-left mono request-id" title={request.request_id}>
                {shortId(request.request_id, 10)}
              </td>
              <td className="num">
                <span className={`status-dot ${request.success ? "is-ok" : "is-fail"}`} />
                <span className="mono">{request.success ? "ok" : "fail"}</span>
              </td>
              <td className="num mono">{fmtNum(request.e2e_latency_ms, 2)}</td>
              <td className="num mono">{fmtNum(request.model_latency_ms, 2)}</td>
              <td className="num mono">{fmtNum(request.queue_delay_ms, 2)}</td>
              <td className="num mono">{fmtNum(request.ttft_ms, 2)}</td>
              <td className="num mono">{fmtNum(request.tpot_ms, 2)}</td>
              <td className="num mono">{request.input_tokens ?? "—"}</td>
              <td className="num mono">{request.output_tokens ?? "—"}</td>
              <td className="align-left mono muted">{request.finish_reason ?? (request.error ? "error" : "—")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function latencyRow(label: string, summary: LatencySummary | null | undefined, note?: string) {
  if (!summary || summary.count === 0) return null;
  return (
    <tr key={label}>
      <td className="align-left">
        {label} {note && <span className="cell-note">{note}</span>}
      </td>
      <td className="num mono muted">{summary.count}</td>
      <td className="num mono">{fmtNum(summary.mean_ms, 2)}</td>
      <td className="num mono">{fmtNum(summary.p50_ms, 2)}</td>
      <td className="num mono">{fmtNum(summary.p95_ms, 2)}</td>
      <td className="num mono">{fmtNum(summary.p99_ms, 2)}</td>
    </tr>
  );
}

function RunInspector({
  runItem,
}: {
  runItem: RunItem;
}) {
  const run: BenchmarkResult = runItem.data;
  const lat = run.latency;
  const tp = run.throughput;
  const tok = run.tokens;
  const mem = run.memory;

  const percentileData = [
    { label: "P50", value: lat.p50_ms, color: PALETTE.blue },
    { label: "P90", value: lat.p90_ms, color: PALETTE.blue },
    { label: "P95", value: lat.p95_ms, color: PALETTE.amber },
    { label: "P99", value: lat.p99_ms, color: PALETTE.signal },
    { label: "Mean", value: lat.mean_ms, color: PALETTE.green },
  ].map((d) => ({
    label: d.label,
    value: d.value,
    display: d.value >= 1000 ? `${(d.value / 1000).toFixed(2)}s` : d.value.toFixed(1),
    color: d.color,
  }));

  const requestsSorted = useMemo(() => {
    const hasPerf = run.requests.every((r) => typeof r.started_at_perf === "number");
    if (hasPerf) {
      return [...run.requests].sort((a, b) => (a.started_at_perf ?? 0) - (b.started_at_perf ?? 0));
    }
    return run.requests;
  }, [run.requests]);

  const scatterPoints = requestsSorted.map((request, index) => ({
    x: index + 1,
    y: request.e2e_latency_ms,
    color: request.success ? PALETTE.blue : PALETTE.bad,
    label: `Request ${index + 1} · ${shortId(request.request_id, 8)}`,
    meta: [
      { label: "E2E latency", value: `${request.e2e_latency_ms.toFixed(2)} ms` },
      { label: "TTFT", value: request.ttft_ms !== null ? `${request.ttft_ms.toFixed(2)} ms` : "—" },
      { label: "Queue", value: `${request.queue_delay_ms.toFixed(2)} ms` },
      { label: "Out tokens", value: request.output_tokens !== null ? String(request.output_tokens) : "—" },
      { label: "State", value: request.success ? "completed" : `failed${request.error ? `: ${request.error}` : ""}` },
    ],
  }));

  const successRate = tp.total_requests > 0 ? (tp.completed_requests / tp.total_requests) * 100 : 0;
  const totalTok = tok.total_tokens || tok.total_input_tokens + tok.total_output_tokens;
  const inputShare = totalTok > 0 ? (tok.total_input_tokens / totalTok) * 100 : 0;

  return (
    <>
      <div className="run-banner">
        <div className="run-banner-main">
          <div className="run-banner-id mono">
            <span className="led-dot" aria-hidden="true" />
            RUN {run.run_id}
          </div>
          <div className="run-banner-title">
            {run.backend} <span>/</span> {run.model ?? "model"}
          </div>
          <div className="run-banner-chips">
            <Chip label="Device" value={run.device} />
            <Chip label="Precision" value={run.precision} />
            <Chip label="Concurrency" value={`c=${run.concurrency}`} />
            <Chip label="Batch" value={String(run.batch_size)} />
            <Chip label="Iterations" value={`${run.measurement_iterations} measured · ${run.warmup_iterations} warm-up`} />
          </div>
        </div>
        <div className="run-banner-side mono">
          <div>{fmtTimestamp(run.timestamp)}</div>
          <div className="run-banner-file">{runItem.name}</div>
        </div>
      </div>

      <div className="readout-strip readout-strip-6">
        <Readout
          label="Throughput"
          value={fmtNum(tp.requests_per_second, 2)}
          unit="req/s"
          sub={`${tp.completed_requests}/${tp.total_requests} completed · ${tp.wall_time_seconds.toFixed(3)} s wall`}
          accent={PALETTE.signal}
        />
        <Readout
          label="Mean E2E latency"
          value={fmtNum(lat.mean_ms, 2)}
          unit="ms"
          sub={`median ${fmtNum(lat.p50_ms, 2)} ms · σ ${fmtNum(lat.std_ms, 2)} ms`}
          accent={PALETTE.blue}
        />
        <Readout
          label="P95 / P99"
          value={fmtNum(lat.p95_ms, 2)}
          unit="ms"
          sub={`P99 ${fmtNum(lat.p99_ms, 2)} ms · max ${fmtNum(lat.max_ms, 2)} ms`}
          accent={PALETTE.amber}
        />
        <Readout
          label="Output throughput"
          value={fmtNum(tp.output_tokens_per_second, 1)}
          unit="tok/s"
          sub={`${tok.total_output_tokens} out / ${tok.total_input_tokens} in tokens${tok.any_estimated ? " · estimated" : ""}`}
          accent={PALETTE.green}
        />
        <Readout
          label="Success rate"
          value={tp.failed_requests === 0 ? "100.0" : fmtNum(successRate, 1)}
          unit="%"
          sub={`${tp.failed_requests} failed · ${run.errors.length} recorded errors`}
          accent={tp.failed_requests === 0 ? PALETTE.green : PALETTE.bad}
        />
        <Readout
          label="Peak process RSS"
          value={fmtNum(mem.peak_process_rss_mb, 1)}
          unit="MB"
          sub={mem.cuda_available ? `CUDA peak ${fmtNum(mem.cuda_peak_allocated_mb, 1)} MB` : "CUDA not used in this run"}
          accent={PALETTE.violet}
        />
      </div>

      <div className="grid grid-12">
        <Panel
          className="col-12"
          eyebrow="Latency profile"
          title="Percentile ladder and series breakdown"
        >
          <div className="split-latency">
            <div>
              <BarChart
                data={percentileData}
                height={256}
                yLabel="End-to-end latency (ms)"
                xLabel="Statistic"
                formatValue={(v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1))}
              />
            </div>
            <div className="table-scroll table-scroll-inline">
              <table className="data-table compact-table">
                <thead>
                  <tr>
                    <th className="align-left">Series</th>
                    <th>Count</th>
                    <th>Mean</th>
                    <th>P50</th>
                    <th>P95</th>
                    <th>P99</th>
                  </tr>
                </thead>
                <tbody>
                  {latencyRow("End-to-end", lat.e2e)}
                  {latencyRow("Model execution", lat.model_execution)}
                  {latencyRow("Queue delay", lat.queue_delay)}
                  {latencyRow("TTFT", lat.ttft, lat.ttft_estimated ? "approx" : undefined)}
                  {latencyRow("TPOT", lat.tpot)}
                  {latencyRow("ITL", lat.itl)}
                </tbody>
              </table>
              <div className="table-caption table-caption-inline">
                All values in milliseconds. Missing series are omitted rather than estimated.
              </div>
            </div>
          </div>
        </Panel>

        <Panel
          className="col-7"
          eyebrow="Channel record · Requests"
          title="Per-request E2E latency"
          actions={
            <ChannelLegend
              items={[
                { channel: "CH A", label: "Completed request", color: PALETTE.blue },
                { channel: "CH B", label: "Failed", color: PALETTE.bad },
              ]}
            />
          }
        >
          <ScatterChart
            points={scatterPoints}
            height={270}
            xLabel="Request sequence (start order)"
            yLabel="End-to-end latency (ms)"
            xFormat={(v) => v.toFixed(0)}
            yFormat={(v) => v.toFixed(0)}
            referenceLines={[
              { y: lat.p50_ms, label: `P50 ${lat.p50_ms.toFixed(1)} ms`, color: PALETTE.blue },
              { y: lat.p95_ms, label: `P95 ${lat.p95_ms.toFixed(1)} ms`, color: PALETTE.signal },
            ]}
          />
          <div className="panel-footnote">
            <span className="mono">SERIES</span> {requestsSorted.length} recorded requests ·{" "}
            {fmtNum(lat.min_ms, 2)}–{fmtNum(lat.max_ms, 2)} ms range
          </div>
        </Panel>

        <Panel className="col-5" eyebrow="Accounting" title="Throughput and tokens">
          <dl className="spec-list spec-list-compact">
            <div className="spec-row">
              <dt className="mono">Wall-clock window</dt>
              <dd className="mono">{tp.wall_time_seconds.toFixed(4)} s</dd>
            </div>
            <div className="spec-row">
              <dt className="mono">Request rate</dt>
              <dd className="mono">{fmtNum(tp.requests_per_second, 3)} req/s</dd>
            </div>
            <div className="spec-row">
              <dt className="mono">Input token rate</dt>
              <dd className="mono">{fmtNum(tp.input_tokens_per_second, 2)} tok/s</dd>
            </div>
            <div className="spec-row">
              <dt className="mono">Output token rate</dt>
              <dd className="mono">{fmtNum(tp.output_tokens_per_second, 2)} tok/s</dd>
            </div>
            <div className="spec-row">
              <dt className="mono">Per-request output</dt>
              <dd className="mono">{fmtNum(tok.per_request_output_tokens_per_sec_mean, 2)} tok/s mean</dd>
            </div>
            <div className="spec-row">
              <dt className="mono">Token totals</dt>
              <dd className="mono">
                {tok.total_input_tokens} in / {tok.total_output_tokens} out
              </dd>
            </div>
            <div className="spec-row">
              <dt className="mono">Token source</dt>
              <dd className="mono">{tok.token_sources.join(", ") || "unavailable"}</dd>
            </div>
          </dl>
          {totalTok > 0 && (
            <div className="token-split">
              <div className="token-split-head mono">
                <span>TOKEN MIX</span>
                <span>INPUT {inputShare.toFixed(0)}% · OUTPUT {(100 - inputShare).toFixed(0)}%</span>
              </div>
              <div className="token-split-bar">
                <div style={{ width: `${inputShare}%`, background: PALETTE.blue }} />
                <div style={{ width: `${100 - inputShare}%`, background: PALETTE.signal }} />
              </div>
            </div>
          )}
        </Panel>

        <Panel
          className="col-12"
          eyebrow="Sample ledger"
          title={`Recorded requests (${run.requests.length})`}
          actions={<span className="panel-hint mono">CLICK A COLUMN TO SORT</span>}
          flush
        >
          <RequestTable requests={run.requests} />
        </Panel>

        {run.errors.length > 0 && (
          <Panel className="col-12" eyebrow="Failure log" title={`Errors (${run.errors.length})`}>
            <ul className="error-list">
              {run.errors.slice(0, 50).map((error, index) => (
                <li key={index} className="mono">
                  {error}
                </li>
              ))}
            </ul>
          </Panel>
        )}

        <Panel className="col-12" eyebrow="Reproducibility" title="Configuration and environment">
          <div className="details-grid">
            <details>
              <summary>
                <span className="mono">CONFIG</span> Redacted run configuration
                <ChevronDown size={14} className="details-chevron" />
              </summary>
              <pre>{JSON.stringify(run.config, null, 2)}</pre>
            </details>
            <details>
              <summary>
                <span className="mono">ENVIRONMENT</span> Host and runtime metadata
                <ChevronDown size={14} className="details-chevron" />
              </summary>
              <pre>{JSON.stringify(run.environment, null, 2)}</pre>
            </details>
          </div>
        </Panel>
      </div>
    </>
  );
}

export function BenchmarkingView({
  runs,
  comparisons,
  selectedRunId,
  selectedComparisonId,
  onSelectRun,
  onSelectComparison,
  tab,
  onTabChange,
  onInspectRunId,
}: Props) {
  const selectedRun = runs.find((r) => r.id === selectedRunId) ?? runs[0] ?? null;
  const selectedComparison =
    comparisons.find((c) => c.id === selectedComparisonId) ?? comparisons[0] ?? null;

  const effectiveTab: BenchTab = tab === "run" && !selectedRun ? "sweep" : tab === "sweep" && !selectedComparison && selectedRun ? "run" : tab;

  return (
    <div className="view">
      <PageHeader
        eyebrow="Workbench · Benchmarking"
        title="Benchmarking"
        description={
          effectiveTab === "sweep"
            ? "Compare concurrency levels and backends across latency, throughput, and memory. Read trade-offs, not a single winner."
            : "Inspect one measured run: percentile ladder, per-request timeline, token accounting, and the exact sampled ledger."
        }
      >
        {effectiveTab === "sweep" ? (
          <Select
            id="comparison-select"
            label="Comparison set"
            value={selectedComparison?.id ?? ""}
            onChange={onSelectComparison}
            options={comparisons.map((c) => ({
              value: c.id,
              label: `${c.name} · ${c.data.runs.length} runs`,
            }))}
            minWidth={280}
          />
        ) : (
          <Select
            id="run-select"
            label="Benchmark run"
            value={selectedRun?.id ?? ""}
            onChange={onSelectRun}
            options={runs.map((r) => ({
              value: r.id,
              label: `${r.data.backend} · c=${r.data.concurrency} · ${shortId(r.data.run_id)} · ${r.name}`,
            }))}
            minWidth={300}
          />
        )}
      </PageHeader>

      <div className="toolbar-row">
        <Segmented<BenchTab>
          ariaLabel="Benchmarking view"
          value={effectiveTab}
          onChange={onTabChange}
          options={[
            { value: "sweep", label: "Sweep comparison", count: comparisons.length, icon: <Layers size={14} /> },
            { value: "run", label: "Run inspector", count: runs.length, icon: <Gauge size={14} /> },
          ]}
        />
        <div className="toolbar-note mono">
          {effectiveTab === "sweep"
            ? selectedComparison
              ? `${selectedComparison.data.pairwise.length} pairwise comparisons · baseline is first run`
              : "NO COMPARISON LOADED"
            : selectedRun
              ? `${selectedRun.data.requests.length} requests · ${selectedRun.data.system_samples.length} telemetry samples`
              : "NO RUN LOADED"}
        </div>
      </div>

      {effectiveTab === "sweep" ? (
        selectedComparison ? (
          <SweepView comparison={selectedComparison} allRuns={runs} onInspectRunId={onInspectRunId} />
        ) : (
          <Panel>
            <EmptyState
              icon={<BarChart3 size={22} />}
              title="No comparison set loaded"
              action={
                runs.length > 0 ? (
                  <button type="button" className="btn btn-primary" onClick={() => onTabChange("run")}>
                    Open run inspector
                  </button>
                ) : undefined
              }
            >
              A comparison is saved by <span className="mono">BenchmarkComparison.save("comparison.json")</span>{" "}
              and contains a <span className="mono">runs</span> summary plus <span className="mono">pairwise</span>{" "}
              deltas. Import one, or run the concurrency-sweep example to generate it.
            </EmptyState>
          </Panel>
        )
      ) : selectedRun ? (
        <RunInspector runItem={selectedRun} />
      ) : (
        <Panel>
          <EmptyState
            icon={<FileJson size={22} />}
            title="No benchmark run loaded"
          >
            Import a saved <span className="mono">BenchmarkResult</span> JSON (from{" "}
            <span className="mono">result.report(format="json", output_path=...)</span>) to inspect request-level
            detail.
          </EmptyState>
        </Panel>
      )}
    </div>
  );
}
