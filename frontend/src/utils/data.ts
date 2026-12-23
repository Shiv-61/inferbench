import type {
  BenchmarkComparisonData,
  BenchmarkResult,
  ChromeTraceData,
  ChromeTraceEvent,
  DatasetItem,
  DatasetKind,
  LiveTelemetryPayload,
  ProfileResult,
  TelemetrySource,
} from "../types";
import { basename } from "./format";

let importCounter = 0;

function nextId(kind: DatasetKind, name: string): string {
  importCounter += 1;
  return `${kind}:${name}:${importCounter}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function looksLikeTraceEvent(value: unknown): boolean {
  return isRecord(value) && typeof value.ph === "string" && typeof value.ts === "number";
}

export function detectKind(value: unknown): DatasetKind | null {
  if (Array.isArray(value)) {
    if (value.length > 0 && value.every(looksLikeTraceEvent)) return "trace";
    return null;
  }
  if (!isRecord(value)) return null;
  if (Array.isArray(value.traceEvents)) return "trace";
  if (Array.isArray(value.runs) && value.runs.length > 0 && Array.isArray(value.pairwise)) {
    return "comparison";
  }
  if (
    Array.isArray(value.operators) &&
    Array.isArray(value.layers) &&
    typeof value.duration_ms === "number" &&
    isRecord(value.memory)
  ) {
    return "profile";
  }
  if (
    typeof value.run_id === "string" &&
    isRecord(value.latency) &&
    isRecord(value.throughput) &&
    isRecord(value.memory)
  ) {
    return "run";
  }
  return null;
}

function makeItem(
  kind: DatasetKind,
  data: unknown,
  name: string,
  source: "disk" | "imported",
  idSuffix = "",
  path?: string,
): DatasetItem {
  const displayName = idSuffix ? `${name} #${idSuffix}` : name;
  const base = { id: nextId(kind, displayName), name: displayName, source, path };
  switch (kind) {
    case "run":
      return { ...base, kind, data: data as BenchmarkResult };
    case "comparison":
      return { ...base, kind, data: data as BenchmarkComparisonData };
    case "profile":
      return { ...base, kind, data: data as ProfileResult };
    case "trace": {
      const traceData: ChromeTraceData = Array.isArray(data)
        ? { traceEvents: data as ChromeTraceEvent[] }
        : (data as ChromeTraceData);
      return { ...base, kind, data: traceData };
    }
  }
}

export function parseJsonDatasets(
  json: unknown,
  fileName: string,
  source: "disk" | "imported" = "imported",
  path?: string,
): DatasetItem[] {
  const kind = detectKind(json);
  if (kind) return [makeItem(kind, json, fileName, source, "", path)];

  if (Array.isArray(json)) {
    const items: DatasetItem[] = [];
    json.forEach((entry, index) => {
      const entryKind = detectKind(entry);
      if (entryKind) {
        items.push(makeItem(entryKind, entry, fileName, source, String(index + 1), path));
      }
    });
    return items;
  }

  if (isRecord(json)) {
    const items: DatasetItem[] = [];
    if (Array.isArray(json.runs) && json.runs.length > 0 && !("pairwise" in json)) {
      json.runs.forEach((entry, index) => {
        if (detectKind(entry) === "run") {
          items.push(makeItem("run", entry, `${fileName} › run`, source, String(index + 1), path));
        }
      });
    }
    for (const key of ["profiles", "results", "benchmarks", "traces"] as const) {
      const entries = json[key];
      if (!Array.isArray(entries)) continue;
      entries.forEach((entry, index) => {
        const entryKind = detectKind(entry);
        if (entryKind) {
          items.push(makeItem(entryKind, entry, `${fileName} › ${key}`, source, String(index + 1), path));
        }
      });
    }
    if (items.length > 0) return items;
  }

  return [];
}

export async function fetchServerArtifacts(): Promise<{
  connected: boolean;
  items: DatasetItem[];
}> {
  try {
    const response = await fetch("/api/artifacts", { cache: "no-store" });
    if (!response.ok) return { connected: false, items: [] };
    const payload = (await response.json()) as {
      artifacts?: Array<{ name: string; path: string; data: unknown }>;
    };
    const items: DatasetItem[] = [];
    for (const entry of payload.artifacts ?? []) {
      const parsed = parseJsonDatasets(entry.data, entry.name, "disk", entry.path);
      items.push(...parsed);
    }
    return { connected: true, items };
  } catch {
    return { connected: false, items: [] };
  }
}

export async function fetchLiveTelemetry(): Promise<LiveTelemetryPayload | null> {
  try {
    const response = await fetch("/api/telemetry/live", { cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as LiveTelemetryPayload;
  } catch {
    return null;
  }
}

export function findTraceForProfile(
  profile: ProfileResult,
  profileName: string,
  traces: Array<DatasetItem & { kind: "trace" }>,
) {
  const wanted = profile.trace_path ? basename(profile.trace_path) : null;
  if (wanted) {
    const byPath = traces.find((trace) => basename(trace.name) === wanted || trace.name === wanted);
    if (byPath) return byPath;
  }
  const stem = profileName.replace(/_result/, "").replace(/\.json$/, "");
  return traces.find((trace) => trace.name.includes(stem) && trace.name.includes("trace"));
}

export function buildTelemetrySources(
  datasets: DatasetItem[],
  liveTelemetry: LiveTelemetryPayload | null = null,
): TelemetrySource[] {
  const sources: TelemetrySource[] = [];

  if (liveTelemetry) {
    sources.push({
      id: `live:host:${liveTelemetry.pid}`,
      label: `Live Host · PID ${liveTelemetry.pid}`,
      kind: "live",
      timestamp: liveTelemetry.timestamp,
      samples: liveTelemetry.system_samples ?? [],
      memory: liveTelemetry.memory,
      gpuStats: liveTelemetry.gpu_stats ?? [],
      environment: liveTelemetry.environment,
      meta: [
        { label: "Source", value: "Live InferBench Server (SSE)" },
        { label: "PID", value: String(liveTelemetry.pid) },
        { label: "Sequence", value: `#${liveTelemetry.seq}` },
        { label: "Capture latency", value: `${liveTelemetry.collect_ms.toFixed(2)} ms` },
        { label: "Interval", value: `${liveTelemetry.interval_seconds} s` },
        { label: "CUDA", value: liveTelemetry.environment.cuda_available ? "available" : "unavailable" },
      ],
    });
  }

  for (const item of datasets) {
    if (item.kind === "run") {
      const run = item.data;
      sources.push({
        id: item.id,
        label: `${run.backend} · ${run.model ?? "model"} · c=${run.concurrency}`,
        kind: "run",
        timestamp: run.timestamp,
        samples: run.system_samples ?? [],
        memory: run.memory,
        gpuStats: run.gpu_stats ?? [],
        environment: run.environment,
        meta: [
          { label: "Backend", value: run.backend },
          { label: "Model", value: run.model ?? "—" },
          { label: "Device", value: run.device },
          { label: "Concurrency", value: String(run.concurrency) },
          { label: "Run ID", value: run.run_id },
          { label: "Iterations", value: `${run.measurement_iterations} measured / ${run.warmup_iterations} warm-up` },
        ],
      });
    }
    if (item.kind === "profile") {
      const profile = item.data;
      sources.push({
        id: item.id,
        label: `${item.name.replace(/\.json$/, "")} · TorchTrace`,
        kind: "profile",
        timestamp: profile.timestamp,
        samples: profile.system_samples ?? [],
        memory: profile.memory,
        gpuStats: profile.gpu_stats ?? [],
        environment: profile.environment,
        meta: [
          { label: "Source", value: item.name },
          { label: "Activities", value: profile.activities.join(" + ") || "cpu" },
          { label: "Duration", value: `${profile.duration_ms.toFixed(2)} ms` },
          { label: "Operators", value: String(profile.operators.length) },
          { label: "Layers", value: String(profile.layers.length) },
          { label: "CUDA", value: profile.cuda_enabled ? "enabled" : "unavailable" },
        ],
      });
    }
  }
  return sources.sort((a, b) => {
    if (a.kind === "live" && b.kind !== "live") return -1;
    if (b.kind === "live" && a.kind !== "live") return 1;
    return b.samples.length - a.samples.length;
  });
}

export function samplesWithElapsed(samples: TelemetrySource["samples"]) {
  if (samples.length === 0) return [];
  const start = new Date(samples[0].timestamp).getTime();
  const validStart = Number.isNaN(start) ? 0 : start;
  return samples.map((sample, index) => {
    const ts = new Date(sample.timestamp).getTime();
    const elapsed = Number.isNaN(ts) ? index : Math.max(0, (ts - validStart) / 1000);
    return {
      ...sample,
      elapsed,
    };
  });
}