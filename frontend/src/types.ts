export interface EnvironmentMetadata {
  library_version: string;
  python_version: string;
  python_implementation: string;
  os: string;
  platform: string;
  cpu_info: string;
  cpu_count_logical: number;
  torch_version: string | null;
  cuda_available: boolean;
  cuda_version: string | null;
  gpu_model: string | null;
  gpu_count: number;
  [key: string]: unknown;
}

export interface BackendMetadata {
  backend: string;
  model: string | null;
  device: string;
  precision: string;
  batch_size: number;
  supports_async: boolean;
  supports_streaming: boolean;
  model_type: string | null;
  parameter_count: number | null;
  extra: Record<string, unknown>;
}

export interface RequestResult {
  request_id: string;
  success: boolean;
  error: string | null;
  e2e_latency_ms: number;
  model_latency_ms: number | null;
  queue_delay_ms: number;
  ttft_ms: number | null;
  ttft_estimated: boolean;
  tpot_ms: number | null;
  itl_ms: number[];
  input_tokens: number | null;
  output_tokens: number | null;
  tokens_estimated: boolean;
  token_source: string;
  finish_reason: string | null;
  started_at_perf: number | null;
  finished_at_perf: number | null;
}

export interface LatencySummary {
  count: number;
  mean_ms: number;
  median_ms: number;
  min_ms: number;
  max_ms: number;
  std_ms: number;
  p50_ms: number;
  p90_ms: number;
  p95_ms: number;
  p99_ms: number;
}

export interface LatencyMetrics {
  mean_ms: number;
  median_ms: number;
  min_ms: number;
  max_ms: number;
  std_ms: number;
  p50_ms: number;
  p90_ms: number;
  p95_ms: number;
  p99_ms: number;
  e2e: LatencySummary;
  model_execution: LatencySummary | null;
  queue_delay: LatencySummary | null;
  ttft: LatencySummary | null;
  ttft_estimated: boolean;
  tpot: LatencySummary | null;
  itl: LatencySummary | null;
}

export interface ThroughputMetrics {
  wall_time_seconds: number;
  total_requests: number;
  completed_requests: number;
  failed_requests: number;
  requests_per_second: number;
  input_tokens_per_second: number | null;
  output_tokens_per_second: number | null;
  total_tokens_per_second: number | null;
}

export interface TokenMetrics {
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  requests_with_input_tokens: number;
  requests_with_output_tokens: number;
  mean_input_tokens_per_request: number | null;
  mean_output_tokens_per_request: number | null;
  per_request_output_tokens_per_sec_mean: number | null;
  aggregate_output_tokens_per_sec: number | null;
  any_estimated: boolean;
  token_sources: string[];
  accounting_notes: string;
}

export interface MemoryMetrics {
  process_rss_mb: number;
  peak_process_rss_mb: number;
  system_memory_total_mb: number;
  system_memory_available_mb: number;
  cuda_available: boolean;
  cuda_allocated_mb: number;
  cuda_reserved_mb: number;
  cuda_peak_allocated_mb: number;
  cuda_peak_reserved_mb: number;
}

export interface GPUStats {
  device_index: number;
  name: string;
  utilization_percent: number | null;
  memory_used_mb: number | null;
  memory_total_mb: number | null;
  memory_utilization_percent: number | null;
  temperature_celsius: number | null;
  power_watts: number | null;
  timestamp: string;
  source: string;
  notes: string;
}

export interface SystemUtilizationSample {
  timestamp: string;
  process_cpu_percent: number;
  system_cpu_percent: number;
  process_rss_mb: number;
}

export interface OperatorStats {
  name: string;
  call_count: number;
  cpu_total_us: number;
  cpu_self_us: number;
  cuda_total_us: number;
  cuda_self_us: number;
  cpu_memory_bytes: number;
  cuda_memory_bytes: number;
  self_cpu_memory_bytes: number;
  self_cuda_memory_bytes: number;
  input_shapes: number[][];
}

export interface LayerStats {
  module_name: string;
  module_type: string;
  call_count: number;
  total_duration_ms: number;
  mean_duration_ms: number;
  max_duration_ms: number;
  input_shapes: number[][];
  output_shapes: number[][];
}

export interface BenchmarkResult {
  timestamp: string;
  run_id: string;
  backend: string;
  model: string | null;
  device: string;
  precision: string;
  batch_size: number;
  concurrency: number;
  warmup_iterations: number;
  measurement_iterations: number;
  config: Record<string, unknown>;
  environment: EnvironmentMetadata;
  backend_metadata: BackendMetadata;
  latency: LatencyMetrics;
  throughput: ThroughputMetrics;
  tokens: TokenMetrics;
  memory: MemoryMetrics;
  gpu_stats: GPUStats[];
  system_samples: SystemUtilizationSample[];
  requests: RequestResult[];
  errors: string[];
}

export interface ProfileResult {
  timestamp: string;
  duration_ms: number;
  activities: string[];
  cuda_enabled: boolean;
  environment: EnvironmentMetadata;
  memory: MemoryMetrics;
  gpu_stats: GPUStats[];
  operators: OperatorStats[];
  layers: LayerStats[];
  system_samples: SystemUtilizationSample[];
  bottlenecks: string[];
  trace_path: string | null;
  hook_overhead_note: string;
}

export interface ComparisonRunSummary {
  run_id: string;
  backend: string;
  model: string | null;
  device: string;
  precision: string;
  concurrency: number;
  mean_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
  requests_per_second: number;
  output_tokens_per_second: number | null;
  peak_process_rss_mb: number;
}

export interface MetricDelta {
  metric: string;
  unit: string;
  baseline_value: number | null;
  candidate_value: number | null;
  absolute_diff: number | null;
  percent_change: number | null;
  direction: "lower_is_better" | "higher_is_better";
  better_run: "baseline" | "candidate" | "tie" | "unavailable";
}

export interface ComparisonPair {
  baseline_label: string;
  candidate_label: string;
  baseline_backend: string;
  candidate_backend: string;
  lower_latency_run: string | null;
  higher_throughput_run: string | null;
  lower_memory_run: string | null;
  deltas: MetricDelta[];
  tradeoffs: string[];
  equivalence_warnings: string[];
}

export interface BenchmarkComparisonData {
  runs: ComparisonRunSummary[];
  pairwise: ComparisonPair[];
}

export interface ChromeTraceEvent {
  name?: string;
  cat?: string;
  ph?: string;
  ts?: number;
  dur?: number;
  pid?: string | number;
  tid?: string | number;
  args?: Record<string, unknown>;
  id?: string | number;
  [key: string]: unknown;
}

export interface ChromeTraceData {
  traceEvents: ChromeTraceEvent[];
  displayTimeUnit?: string;
  baseTimeNanoseconds?: number;
  deviceProperties?: unknown;
  traceName?: string;
  [key: string]: unknown;
}

export type DatasetKind = "run" | "comparison" | "profile" | "trace";

interface DatasetBase {
  id: string;
  name: string;
  source: "disk" | "imported";
  path?: string;
}

export type DatasetItem =
  | (DatasetBase & { kind: "run"; data: BenchmarkResult })
  | (DatasetBase & { kind: "comparison"; data: BenchmarkComparisonData })
  | (DatasetBase & { kind: "profile"; data: ProfileResult })
  | (DatasetBase & { kind: "trace"; data: ChromeTraceData });

export type ViewId = "pipeline" | "monitoring" | "benchmarking" | "tracing";

export interface TelemetrySource {
  id: string;
  label: string;
  kind: "live" | "run" | "profile";
  timestamp: string;
  samples: SystemUtilizationSample[];
  memory: MemoryMetrics;
  gpuStats: GPUStats[];
  environment: EnvironmentMetadata;
  meta: Array<{ label: string; value: string }>;
}

export interface PipelineStage {
  id: string;
  order: number;
  title: string;
  source: string;
  status: string;
  summary: string;
  metrics: Record<string, unknown>;
}

export interface LiveTelemetryPayload {
  seq: number;
  timestamp: string;
  collect_ms: number;
  pid: number;
  interval_seconds: number;
  environment: EnvironmentMetadata;
  memory: MemoryMetrics;
  gpu_stats: GPUStats[];
  system_samples: SystemUtilizationSample[];
  latest_sample: SystemUtilizationSample;
  artifact_count: number;
  pipeline: {
    seq: number;
    timestamp: string;
    stages: PipelineStage[];
  };
}
