import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CheckCircle2, TriangleAlert, Upload } from "lucide-react";
import type { DatasetItem, DatasetKind, LiveTelemetryPayload, ViewId } from "./types";
import {
  buildTelemetrySources,
  fetchLiveTelemetry,
  fetchServerArtifacts,
  parseJsonDatasets,
} from "./utils/data";
import { Sidebar } from "./components/Sidebar";
import { PipelineView } from "./views/PipelineView";
import { MonitoringView } from "./views/MonitoringView";
import { BenchmarkingView, type BenchTab } from "./views/BenchmarkingView";
import { TracingView } from "./views/TracingView";

const VIEW_LABEL: Record<ViewId, string> = {
  pipeline: "Data Pipeline",
  monitoring: "Monitoring",
  benchmarking: "Benchmarking",
  tracing: "Tracing",
};

function readInitialView(): ViewId {
  const hash = window.location.hash.replace(/^#\/?/, "");
  if (hash === "pipeline" || hash === "monitoring" || hash === "benchmarking" || hash === "tracing") {
    return hash;
  }
  return "pipeline";
}

function isRunItem(item: DatasetItem): item is DatasetItem & { kind: "run" } {
  return item.kind === "run";
}
function isComparisonItem(item: DatasetItem): item is DatasetItem & { kind: "comparison" } {
  return item.kind === "comparison";
}
function isProfileItem(item: DatasetItem): item is DatasetItem & { kind: "profile" } {
  return item.kind === "profile";
}
function isTraceItem(item: DatasetItem): item is DatasetItem & { kind: "trace" } {
  return item.kind === "trace";
}

export default function App() {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [liveTelemetry, setLiveTelemetry] = useState<LiveTelemetryPayload | null>(null);
  const [streamStatus, setStreamStatus] = useState<"connecting" | "live" | "paused" | "disconnected">(
    "connecting",
  );
  const [streamPaused, setStreamPaused] = useState(false);
  const [streamGeneration, setStreamGeneration] = useState(0);
  const [view, setView] = useState<ViewId>(readInitialView);
  const [benchTab, setBenchTab] = useState<BenchTab>("sweep");
  const [selectedTelemetryId, setSelectedTelemetryId] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedComparisonId, setSelectedComparisonId] = useState<string | null>(null);
  const [selectedProfileId, setSelectedProfileId] = useState<string | null>(null);
  const [focusTraceId, setFocusTraceId] = useState<string | null>(null);
  const [toast, setToast] = useState<{ tone: "good" | "bad"; text: string } | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const runs = useMemo(() => datasets.filter(isRunItem), [datasets]);
  const comparisons = useMemo(() => datasets.filter(isComparisonItem), [datasets]);
  const profiles = useMemo(() => datasets.filter(isProfileItem), [datasets]);
  const traces = useMemo(() => datasets.filter(isTraceItem), [datasets]);
  const telemetrySources = useMemo(
    () => buildTelemetrySources(datasets, liveTelemetry),
    [datasets, liveTelemetry],
  );

  const loadServerData = useCallback(async () => {
    setLoading(true);
    const [artifactRes, liveRes] = await Promise.all([
      fetchServerArtifacts(),
      fetchLiveTelemetry(),
    ]);
    if (artifactRes.connected) {
      setDatasets((prev) => {
        const importedOnly = prev.filter((item) => item.source === "imported");
        return [...artifactRes.items, ...importedOnly];
      });
    }
    if (liveRes) {
      setLiveTelemetry(liveRes);
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    void loadServerData();
  }, [loadServerData]);

  useEffect(() => {
    if (streamPaused) {
      setStreamStatus(liveTelemetry ? "paused" : "disconnected");
      return;
    }

    setStreamStatus("connecting");
    const es = new EventSource("/api/telemetry/stream");

    const onTelemetry = (event: MessageEvent<string>) => {
      try {
        const parsed = JSON.parse(event.data) as LiveTelemetryPayload;
        setLiveTelemetry(parsed);
        setStreamStatus("live");
      } catch {
        // Ignore malformed SSE frame
      }
    };

    es.addEventListener("telemetry", onTelemetry as EventListener);
    es.onerror = () => {
      setStreamStatus("disconnected");
      es.close();
    };

    return () => {
      es.removeEventListener("telemetry", onTelemetry as EventListener);
      es.close();
    };
  }, [streamPaused, streamGeneration]);

  useEffect(() => {
    setSelectedTelemetryId((prev) =>
      sourcesContain(telemetrySources, prev) ? prev : telemetrySources[0]?.id ?? null,
    );
    setSelectedRunId((prev) => (runs.some((r) => r.id === prev) ? prev : runs[0]?.id ?? null));
    setSelectedComparisonId((prev) =>
      comparisons.some((c) => c.id === prev) ? prev : comparisons[0]?.id ?? null,
    );
    setSelectedProfileId((prev) =>
      profiles.some((p) => p.id === prev) ? prev : profiles[0]?.id ?? null,
    );
  }, [datasets, telemetrySources, runs, comparisons, profiles]);

  useEffect(() => {
    window.history.replaceState(null, "", `#${view}`);
  }, [view]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 4600);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const navigate = useCallback((next: ViewId) => {
    setView(next);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const handleReconnect = useCallback(() => {
    setStreamPaused(false);
    setStreamGeneration((g) => g + 1);
    void loadServerData();
  }, [loadServerData]);

  const handleSelectItem = useCallback((item: DatasetItem) => {
    switch (item.kind) {
      case "run":
        setSelectedRunId(item.id);
        setBenchTab("run");
        setView("benchmarking");
        break;
      case "comparison":
        setSelectedComparisonId(item.id);
        setBenchTab("sweep");
        setView("benchmarking");
        break;
      case "profile":
        setSelectedProfileId(item.id);
        setFocusTraceId(null);
        setView("tracing");
        break;
      case "trace":
        setFocusTraceId(item.id);
        setView("tracing");
        break;
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const handleFiles = useCallback(async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;
    const imported: DatasetItem[] = [];
    const errors: string[] = [];

    for (const file of files) {
      try {
        const text = await file.text();
        const parsedJson: unknown = JSON.parse(text);
        const parsedItems = parseJsonDatasets(parsedJson, file.name, "imported");
        if (parsedItems.length === 0) {
          errors.push(`${file.name}: not a benchmark run, comparison, profile, or trace`);
        } else {
          imported.push(...parsedItems);
        }
      } catch (error) {
        errors.push(`${file.name}: ${error instanceof Error ? error.message : "invalid JSON"}`);
      }
    }

    if (imported.length > 0) {
      setDatasets((prev) => [...prev, ...imported]);
      const priority: DatasetKind[] = ["profile", "trace", "comparison", "run"];
      const primaryKind = priority.find((kind) => imported.some((item) => item.kind === kind));
      const primary = imported.find((item) => item.kind === primaryKind);
      if (primary) {
        if (primary.kind === "profile") {
          setSelectedProfileId(primary.id);
          setFocusTraceId(null);
          setView("tracing");
        } else if (primary.kind === "trace") {
          setFocusTraceId(primary.id);
          setView("tracing");
        } else if (primary.kind === "comparison") {
          setSelectedComparisonId(primary.id);
          setBenchTab("sweep");
          setView("benchmarking");
        } else {
          setSelectedRunId(primary.id);
          setBenchTab("run");
          setView("benchmarking");
        }
      }
      const suffix = errors.length ? ` · ${errors.length} file(s) skipped` : "";
      setToast({
        tone: errors.length ? "bad" : "good",
        text: `Imported ${imported.length} artifact${imported.length === 1 ? "" : "s"}${suffix}.`,
      });
      if (errors.length) console.warn("InferBench import issues:", errors);
    } else {
      setToast({
        tone: "bad",
        text: errors[0] ?? "No recognized InferBench JSON artifacts found.",
      });
    }
  }, []);

  useEffect(() => {
    let depth = 0;
    const hasFiles = (evt: DragEvent) => Array.from(evt.dataTransfer?.types ?? []).includes("Files");
    const onDragEnter = (evt: DragEvent) => {
      if (!hasFiles(evt)) return;
      evt.preventDefault();
      depth += 1;
      setDragActive(true);
    };
    const onDragOver = (evt: DragEvent) => {
      if (!hasFiles(evt)) return;
      evt.preventDefault();
      if (evt.dataTransfer) evt.dataTransfer.dropEffect = "copy";
    };
    const onDragLeave = (evt: DragEvent) => {
      if (!hasFiles(evt)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragActive(false);
    };
    const onDrop = (evt: DragEvent) => {
      if (!hasFiles(evt)) return;
      evt.preventDefault();
      depth = 0;
      setDragActive(false);
      if (evt.dataTransfer?.files?.length) void handleFiles(evt.dataTransfer.files);
    };
    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [handleFiles]);

  const highlightIds = useMemo(() => {
    const ids = new Set<string>();
    if (view === "monitoring" && selectedTelemetryId) ids.add(selectedTelemetryId);
    if (view === "benchmarking") {
      if (benchTab === "sweep" && selectedComparisonId) ids.add(selectedComparisonId);
      if (benchTab === "run" && selectedRunId) ids.add(selectedRunId);
    }
    if (view === "tracing") {
      if (selectedProfileId) ids.add(selectedProfileId);
      if (focusTraceId) ids.add(focusTraceId);
    }
    return ids;
  }, [view, benchTab, selectedTelemetryId, selectedComparisonId, selectedRunId, selectedProfileId, focusTraceId]);

  const openPicker = () => fileInputRef.current?.click();

  const handleInspectRunId = useCallback(
    (runId: string) => {
      const match = datasets.find((item) => item.kind === "run" && item.data.run_id === runId);
      if (match) {
        setSelectedRunId(match.id);
        setBenchTab("run");
        setView("benchmarking");
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    },
    [datasets],
  );

  const liveConnected = streamStatus === "live" || liveTelemetry !== null;

  return (
    <div className="app-shell">
      <Sidebar
        view={view}
        onNavigate={navigate}
        datasets={datasets}
        highlightIds={highlightIds}
        onSelectItem={handleSelectItem}
        onImport={openPicker}
        loading={loading}
        liveSampleCount={liveTelemetry?.system_samples.length ?? 0}
        liveConnected={liveConnected}
      />

      <div className="workspace">
        <header className="topbar">
          <div className="breadcrumb mono">
            <span>WORKBENCH</span>
            <i>/</i>
            <strong>{VIEW_LABEL[view]}</strong>
          </div>
          <div className="topbar-right">
            <span className="status-chip mono">
              <span
                className={`led ${
                  streamStatus === "connecting"
                    ? "is-pulsing"
                    : streamStatus === "disconnected"
                      ? "is-off"
                      : ""
                }`}
                aria-hidden="true"
              />
              {streamStatus === "live"
                ? `LIVE STREAM #${liveTelemetry?.seq ?? 0} · ${datasets.length} ARTIFACT${datasets.length === 1 ? "" : "S"}`
                : streamStatus === "paused"
                  ? `PAUSED · ${datasets.length} ARTIFACT${datasets.length === 1 ? "" : "S"}`
                  : loading
                    ? "CONNECTING TO INFERBENCH"
                    : `OFFLINE · ${datasets.length} ARTIFACT${datasets.length === 1 ? "" : "S"}`}
            </span>
            <button type="button" className="btn btn-dark btn-small" onClick={openPicker}>
              <Upload size={13} aria-hidden="true" /> Import JSON
            </button>
          </div>
        </header>

        <main className="bench">
          {view === "pipeline" && (
            <PipelineView
              liveTelemetry={liveTelemetry}
              streamStatus={streamStatus}
              paused={streamPaused}
              onTogglePause={() => setStreamPaused((p) => !p)}
              onReconnect={handleReconnect}
              datasets={datasets}
              onSelectItem={handleSelectItem}
              onImport={openPicker}
            />
          )}
          {view === "monitoring" && (
            <MonitoringView
              sources={telemetrySources}
              selectedId={selectedTelemetryId}
              onSelect={setSelectedTelemetryId}
            />
          )}
          {view === "benchmarking" && (
            <BenchmarkingView
              runs={runs}
              comparisons={comparisons}
              selectedRunId={selectedRunId}
              selectedComparisonId={selectedComparisonId}
              onSelectRun={setSelectedRunId}
              onSelectComparison={setSelectedComparisonId}
              tab={benchTab}
              onTabChange={setBenchTab}
              onInspectRunId={handleInspectRunId}
            />
          )}
          {view === "tracing" && (
            <TracingView
              profiles={profiles}
              traces={traces}
              selectedProfileId={selectedProfileId}
              onSelectProfile={(id) => {
                setSelectedProfileId(id);
                setFocusTraceId(null);
              }}
              focusTraceId={focusTraceId}
            />
          )}
        </main>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        multiple
        hidden
        onChange={(event) => {
          if (event.target.files?.length) void handleFiles(event.target.files);
          event.target.value = "";
        }}
      />

      {dragActive && (
        <div className="drop-overlay" aria-hidden="true">
          <div className="drop-card">
            <Upload size={26} />
            <div className="drop-title">Drop InferBench artifacts</div>
            <div className="drop-sub mono">
              BENCHMARK RUNS · COMPARISON SETS · TORCHTRACE PROFILES · CHROME TRACES
            </div>
          </div>
        </div>
      )}

      {toast && (
        <div className={`toast toast-${toast.tone}`} role="status">
          {toast.tone === "good" ? <CheckCircle2 size={16} /> : <TriangleAlert size={16} />}
          <span>{toast.text}</span>
        </div>
      )}
    </div>
  );
}

function sourcesContain(sources: Array<{ id: string }>, id: string | null): boolean {
  return Boolean(id && sources.some((s) => s.id === id));
}
