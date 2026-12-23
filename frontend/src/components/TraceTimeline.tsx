import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Minus, Plus, RotateCcw, Search } from "lucide-react";
import type { ChromeTraceData, ChromeTraceEvent } from "../types";
import { clamp, fmtNum, niceTicks } from "../utils/format";
import { useElementWidth } from "./charts";

interface TraceItem {
  id: number;
  name: string;
  cat: string;
  ts: number;
  dur: number;
  pid: string;
  tid: string;
  args: Record<string, unknown>;
  depth: number;
  lane: number;
  color: string;
}

interface TraceTrack {
  key: string;
  label: string;
  sublabel: string;
  items: TraceItem[];
  lanes: TraceItem[][];
}

interface TraceLayout {
  tracks: TraceTrack[];
  start: number;
  end: number;
  events: TraceItem[];
}

const TRACE_COLORS = ["#C8431F", "#1D5575", "#8E6914", "#2B6243", "#5F4385", "#1E6B66"];

function traceColor(name: string): string {
  let hash = 0;
  for (let i = 0; i < name.length; i += 1) hash = (hash * 33 + name.charCodeAt(i)) | 0;
  return TRACE_COLORS[Math.abs(hash) % TRACE_COLORS.length];
}

const IGNORED_CATS = new Set(["Trace"]);
const IGNORED_PREFIXES = ["PyTorch Profiler"];

function buildLayout(trace: ChromeTraceData): TraceLayout {
  const rawEvents: ChromeTraceEvent[] = Array.isArray(trace.traceEvents) ? trace.traceEvents : [];
  const processNames = new Map<string, string>();
  const threadNames = new Map<string, string>();

  for (const evt of rawEvents) {
    if (evt.ph !== "M" || !evt.args) continue;
    const pid = String(evt.pid ?? "");
    const tid = String(evt.tid ?? "");
    const label = typeof evt.args.name === "string" ? evt.args.name : null;
    if (evt.name === "process_name" && label) processNames.set(pid, label);
    if (evt.name === "thread_name" && label) threadNames.set(`${pid}:${tid}`, label);
  }

  const complete = rawEvents.filter((evt) => {
    if (evt.ph !== "X") return false;
    if (typeof evt.ts !== "number" || typeof evt.dur !== "number") return false;
    if (!(evt.dur > 0)) return false;
    const name = String(evt.name ?? "unknown");
    const cat = String(evt.cat ?? "");
    if (IGNORED_CATS.has(cat)) return false;
    if (IGNORED_PREFIXES.some((prefix) => name.startsWith(prefix))) return false;
    return true;
  });

  // Fallback: if filtered set is empty, include every complete event.
  const source = complete.length > 0 ? complete : rawEvents.filter((e) => e.ph === "X" && typeof e.ts === "number" && typeof e.dur === "number");

  const byTrack = new Map<string, ChromeTraceEvent[]>();
  for (const evt of source) {
    const pid = String(evt.pid ?? "0");
    const tid = String(evt.tid ?? "0");
    const key = `${pid}:${tid}`;
    const list = byTrack.get(key);
    if (list) list.push(evt);
    else byTrack.set(key, [evt]);
  }

  let idCounter = 0;
  const tracks: TraceTrack[] = [];
  const allItems: TraceItem[] = [];

  for (const [key, evts] of byTrack.entries()) {
    const [pid, tid] = key.split(":");
    const sorted = [...evts].sort((a, b) => {
      const tsDiff = (a.ts as number) - (b.ts as number);
      if (tsDiff !== 0) return tsDiff;
      return (b.dur as number) - (a.dur as number);
    });

    const lanes: TraceItem[][] = [];
    const stackEnd: number[] = [];
    const items: TraceItem[] = [];

    for (const evt of sorted) {
      const ts = evt.ts as number;
      const dur = evt.dur as number;
      // Pop finished intervals; nested calls stack, siblings reuse lower lanes.
      while (stackEnd.length > 0 && ts >= stackEnd[stackEnd.length - 1] - 1e-9) {
        stackEnd.pop();
      }
      // Handle slight overlaps that are not true nesting: keep the shallowest free lane.
      let lane = stackEnd.length;
      while (lane > 0 && ts + dur > stackEnd[lane - 1] + 1e-9) {
        lane -= 1;
      }
      if (lane < stackEnd.length && ts < stackEnd[lane] - 1e-9) {
        // Overlapping sibling on same lane: move to a deeper lane.
        let candidate = lane + 1;
        while (candidate < stackEnd.length && ts < stackEnd[candidate] - 1e-9) candidate += 1;
        lane = candidate;
      }
      while (stackEnd.length > lane) stackEnd.pop();
      stackEnd.push(ts + dur);
      while (lanes.length <= lane) lanes.push([]);
      const name = String(evt.name ?? "unknown");
      const item: TraceItem = {
        id: idCounter,
        name,
        cat: String(evt.cat ?? ""),
        ts,
        dur,
        pid,
        tid,
        args: (evt.args ?? {}) as Record<string, unknown>,
        depth: lane,
        lane,
        color: traceColor(name),
      };
      idCounter += 1;
      lanes[lane].push(item);
      items.push(item);
      allItems.push(item);
    }

    const threadLabel = threadNames.get(key) ?? `thread ${tid}`;
    const processLabel = processNames.get(pid) ?? `pid ${pid}`;
    tracks.push({
      key,
      label: threadLabel,
      sublabel: `${processLabel} · ${items.length} ops`,
      items,
      lanes,
    });
  }

  // Put the busiest track first; keep others stable.
  tracks.sort((a, b) => b.items.length - a.items.length);

  if (allItems.length === 0) {
    return { tracks: [], start: 0, end: 1, events: [] };
  }

  const minTs = Math.min(...allItems.map((i) => i.ts));
  const maxTs = Math.max(...allItems.map((i) => i.ts + i.dur));
  const pad = Math.max((maxTs - minTs) * 0.015, 1e-6);
  return { tracks, start: minTs - pad, end: maxTs + pad, events: allItems };
}

function formatDuration(us: number): string {
  if (us >= 1000) return `${fmtNum(us / 1000, 3)} ms`;
  if (us >= 1) return `${fmtNum(us, 1)} µs`;
  return `${fmtNum(us * 1000, 1)} ns`;
}

// Chrome trace timestamps are in microseconds. Format relative offsets with a
// precision that matches the visible window span (also in microseconds).
function formatOffset(us: number, span: number): string {
  if (Math.abs(us) < 1e-9) return "0";
  if (span < 1000) return `${us.toFixed(span < 100 ? 2 : 1)} µs`;
  if (span < 10000) return `${(us / 1000).toFixed(3)} ms`;
  return `${(us / 1000).toFixed(2)} ms`;
}

function fitText(ctx: CanvasRenderingContext2D, text: string, maxWidth: number): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let lo = 0;
  let hi = text.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(`${text.slice(0, mid)}…`).width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return `${text.slice(0, lo).trimEnd()}…`;
}

function niceSpanTicks(start: number, end: number, count = 6): number[] {
  const raw = niceTicks(start, end, count);
  return raw.filter((t) => t >= start - 1e-9 && t <= end + 1e-9);
}

const GUTTER_WIDE = 172;
const AXIS_H = 28;
const LANE_H = 21;
const TRACK_PAD = 8;

interface TraceTimelineProps {
  trace: ChromeTraceData;
  fileName?: string;
}

export function TraceTimeline({ trace, fileName }: TraceTimelineProps) {
  const layout = useMemo(() => buildLayout(trace), [trace]);
  const fullSpan = layout.end - layout.start;
  const [view, setView] = useState<{ start: number; end: number }>({
    start: layout.start,
    end: layout.end,
  });
  const [query, setQuery] = useState("");
  const [hover, setHover] = useState<{ item: TraceItem; x: number; y: number } | null>(null);
  const [dragging, setDragging] = useState<"pan" | "mini" | null>(null);
  const dragRef = useRef<{ x: number; start: number; end: number; moved: boolean; mode: "pan" | "mini" } | null>(null);

  const [wrapRef, wrapWidth] = useElementWidth<HTMLDivElement>();
  const [miniWrapRef, miniWrapWidth] = useElementWidth<HTMLDivElement>();
  const mainCanvasRef = useRef<HTMLCanvasElement>(null);
  const miniCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    setView({ start: layout.start, end: layout.end });
    setHover(null);
    setQuery("");
  }, [layout]);

  const canvasWidth = wrapWidth > 0 ? wrapWidth : 320;
  const miniWidth = miniWrapWidth > 0 ? miniWrapWidth : 280;
  const gutter = canvasWidth < 560 ? 116 : GUTTER_WIDE;
  const plotWidth = Math.max(40, canvasWidth - gutter - 8);

  const trackHeights = useMemo(
    () => layout.tracks.map((t) => Math.max(1, t.lanes.length) * LANE_H + TRACK_PAD),
    [layout.tracks],
  );
  const canvasHeight = AXIS_H + trackHeights.reduce((a, b) => a + b, 0) + 6;

  const trackOffsets = useMemo(() => {
    const offsets: number[] = [];
    let y = AXIS_H + 4;
    for (const h of trackHeights) {
      offsets.push(y);
      y += h;
    }
    return offsets;
  }, [trackHeights]);

  const span = Math.max(1e-9, view.end - view.start);
  const minSpan = Math.max(fullSpan / 4000, 1e-6);

  const normalizeQuery = query.trim().toLowerCase();
  const matchCount = useMemo(
    () =>
      normalizeQuery
        ? layout.events.filter((e) => e.name.toLowerCase().includes(normalizeQuery)).length
        : layout.events.length,
    [layout.events, normalizeQuery],
  );

  const tsToX = useCallback(
    (ts: number) => gutter + ((ts - view.start) / span) * plotWidth,
    [view.start, span, plotWidth, gutter],
  );

  // Draw main timeline
  useLayoutEffect(() => {
    const canvas = mainCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(canvasWidth * dpr);
    canvas.height = Math.round(canvasHeight * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, canvasWidth, canvasHeight);

    ctx.fillStyle = "#F7F6F1";
    ctx.fillRect(0, 0, canvasWidth, canvasHeight);

    // Gutter
    ctx.fillStyle = "#EFECE4";
    ctx.fillRect(0, 0, gutter, canvasHeight);
    ctx.strokeStyle = "#CFCBC0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(gutter + 0.5, 0);
    ctx.lineTo(gutter + 0.5, canvasHeight);
    ctx.stroke();

    // Time grid + axis
    const ticks = niceSpanTicks(view.start, view.end, 7);
    ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#6D757C";
    ctx.fillText("TIME FROM START", 10, 13);

    for (const tick of ticks) {
      const x = tsToX(tick);
      if (x < gutter - 0.5 || x > gutter + plotWidth + 0.5) continue;
      ctx.strokeStyle = "rgba(22, 26, 29, 0.09)";
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x + 0.5, AXIS_H);
      ctx.lineTo(x + 0.5, canvasHeight);
      ctx.stroke();
      ctx.setLineDash([]);
      const label = `${formatOffset(tick - layout.start, fullSpan)}`;
      const labelWidth = ctx.measureText(label).width;
      const labelX = clamp(x, gutter + labelWidth / 2 + 3, gutter + plotWidth - labelWidth / 2 - 3);
      ctx.textAlign = "center";
      ctx.fillStyle = "#4A535B";
      ctx.fillText(label, labelX, AXIS_H / 2 - 1);
    }
    ctx.textAlign = "left";

    // Divider under axis
    ctx.strokeStyle = "#CFCBC0";
    ctx.beginPath();
    ctx.moveTo(0, AXIS_H - 0.5);
    ctx.lineTo(canvasWidth, AXIS_H - 0.5);
    ctx.stroke();

    // Clip plot area
    ctx.save();
    ctx.beginPath();
    ctx.rect(gutter + 1, AXIS_H, plotWidth + 6, canvasHeight - AXIS_H);
    ctx.clip();

    layout.tracks.forEach((track, ti) => {
      const top = trackOffsets[ti];
      const height = trackHeights[ti];

      // Alternating track tint
      if (ti % 2 === 1) {
        ctx.fillStyle = "rgba(22, 26, 29, 0.025)";
        ctx.fillRect(gutter + 1, top - 2, plotWidth + 6, height);
      }

      track.lanes.forEach((lane, li) => {
        const laneY = top + li * LANE_H + 2;
        const barH = LANE_H - 4;
        for (const item of lane) {
          const x0raw = tsToX(item.ts);
          const x1raw = tsToX(item.ts + item.dur);
          if (x1raw < gutter || x0raw > gutter + plotWidth) continue;
          const x0 = Math.max(gutter + 1, x0raw);
          const x1 = Math.min(gutter + plotWidth, x1raw);
          const w = Math.max(1, x1 - x0);
          const matches = !normalizeQuery || item.name.toLowerCase().includes(normalizeQuery);
          ctx.globalAlpha = matches ? 1 : 0.14;
          ctx.fillStyle = item.color;
          if (w > 3) {
            const r = 1.5;
            ctx.beginPath();
            ctx.roundRect(x0, laneY, w, barH, r);
            ctx.fill();
          } else {
            ctx.fillRect(x0 - 0.5, laneY, 1.2, barH);
          }

          if (w > 46) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(x0 + 3, laneY, w - 6, barH);
            ctx.clip();
            ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
            ctx.font = '9.5px "IBM Plex Mono", ui-monospace, monospace';
            ctx.textBaseline = "middle";
            ctx.fillText(item.name, x0 + 5, laneY + barH / 2 + 0.5);
            ctx.restore();
          }

          if (hover && hover.item.id === item.id) {
            ctx.globalAlpha = 1;
            ctx.strokeStyle = "#161A1D";
            ctx.lineWidth = 1.5;
            const hx0 = Math.max(gutter + 1, x0raw);
            const hx1 = Math.min(gutter + plotWidth, x1raw);
            const hw = Math.max(3, hx1 - hx0);
            ctx.strokeRect(hx0 - 0.5, laneY - 1.5, hw + 1, barH + 3);
          }
          ctx.globalAlpha = 1;
        }
      });

      // Track divider
      ctx.strokeStyle = "rgba(22, 26, 29, 0.08)";
      ctx.beginPath();
      ctx.moveTo(gutter + 1, top + height - 1.5);
      ctx.lineTo(canvasWidth, top + height - 1.5);
      ctx.stroke();
    });
    ctx.restore();

    // Gutters sit outside the plot clip, so draw track labels afterwards.
    layout.tracks.forEach((track, ti) => {
      const top = trackOffsets[ti];
      const height = trackHeights[ti];
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, top, gutter - 2, height);
      ctx.clip();
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#161A1D";
      ctx.font = '600 10.5px "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillText(fitText(ctx, track.label, gutter - 22), 10, top + 12);
      ctx.fillStyle = "#7B8288";
      ctx.font = '9px "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillText(fitText(ctx, track.sublabel, gutter - 22), 10, top + 25);
      if (ti < layout.tracks.length - 1) {
        ctx.strokeStyle = "rgba(22, 26, 29, 0.08)";
        ctx.beginPath();
        ctx.moveTo(0, top + height - 1.5);
        ctx.lineTo(gutter, top + height - 1.5);
        ctx.stroke();
      }
      ctx.restore();
    });
  }, [
    canvasWidth,
    canvasHeight,
    plotWidth,
    gutter,
    view.start,
    view.end,
    layout,
    trackOffsets,
    trackHeights,
    span,
    tsToX,
    hover,
    normalizeQuery,
    fullSpan,
  ]);

  // Draw minimap
  useLayoutEffect(() => {
    const canvas = miniCanvasRef.current;
    if (!canvas) return;
    const miniW = miniWidth;
    const miniH = 30;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(miniW * dpr);
    canvas.height = Math.round(miniH * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, miniW, miniH);
    ctx.fillStyle = "#EFECE4";
    ctx.fillRect(0, 0, miniW, miniH);

    const trackCount = Math.max(1, layout.tracks.length);
    const bandH = (miniH - 6) / trackCount;
    layout.tracks.forEach((track, ti) => {
      const y = 3 + ti * bandH;
      for (const item of track.items) {
        const x = ((item.ts - layout.start) / (fullSpan || 1)) * miniW;
        const w = Math.max(1, (item.dur / (fullSpan || 1)) * miniW);
        ctx.fillStyle = "rgba(22, 26, 29, 0.38)";
        ctx.fillRect(x, y, w, Math.max(1.5, bandH - 1));
      }
    });

    const vx0 = ((view.start - layout.start) / (fullSpan || 1)) * miniW;
    const vx1 = ((view.end - layout.start) / (fullSpan || 1)) * miniW;
    ctx.fillStyle = "rgba(216, 69, 31, 0.16)";
    ctx.fillRect(vx0, 0, Math.max(3, vx1 - vx0), miniH);
    ctx.strokeStyle = "#D8451F";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(vx0 + 0.75, 0.75, Math.max(3, vx1 - vx0) - 1.5, miniH - 1.5);

    ctx.strokeStyle = "rgba(22, 26, 29, 0.22)";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, miniW - 1, miniH - 1);
  }, [miniWidth, layout, view.start, view.end, fullSpan]);

  const zoomBy = useCallback(
    (factor: number, anchorX?: number) => {
      setView((cur) => {
        const curSpan = cur.end - cur.start;
        const newSpan = clamp(curSpan * factor, minSpan, fullSpan);
        const f = anchorX === undefined ? 0.5 : clamp((anchorX - gutter) / plotWidth, 0, 1);
        const pivot = cur.start + f * curSpan;
        let newStart = pivot - f * newSpan;
        newStart = clamp(newStart, layout.start, layout.end - newSpan);
        return { start: newStart, end: newStart + newSpan };
      });
    },
    [minSpan, fullSpan, plotWidth, gutter, layout.start, layout.end],
  );

  const findItemAt = useCallback(
    (x: number, y: number): TraceItem | null => {
      if (x < gutter || x > gutter + plotWidth) return null;
      const ts = view.start + ((x - gutter) / plotWidth) * span;
      const tolerance = (3 / plotWidth) * span;
      for (let ti = 0; ti < layout.tracks.length; ti += 1) {
        const top = trackOffsets[ti];
        const height = trackHeights[ti];
        if (y < top || y > top + height) continue;
        const lanes = layout.tracks[ti].lanes;
        const li = Math.floor((y - top) / LANE_H);
        if (li < 0 || li >= lanes.length) return null;
        const lane = lanes[li];
        for (const item of lane) {
          if (ts >= item.ts - tolerance && ts <= item.ts + item.dur + tolerance) return item;
        }
        return null;
      }
      return null;
    },
    [view.start, plotWidth, gutter, span, layout.tracks, trackOffsets, trackHeights],
  );

  const handlePointerDown = (evt: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = evt.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const x = evt.clientX - rect.left;
    const y = evt.clientY - rect.top;
    if (x < gutter) {
      // Clicking a track label zooms to that track's extent
      for (let ti = 0; ti < layout.tracks.length; ti += 1) {
        const top = trackOffsets[ti];
        const height = trackHeights[ti];
        if (y >= top && y <= top + height) {
          const items = layout.tracks[ti].items;
          if (items.length === 0) return;
          const min = Math.min(...items.map((i) => i.ts));
          const max = Math.max(...items.map((i) => i.ts + i.dur));
          const pad = (max - min) * 0.04;
          const ns = Math.max(layout.start, min - pad);
          const ne = Math.min(layout.end, max + pad);
          setView({ start: ns, end: Math.max(ne, ns + minSpan) });
          return;
        }
      }
      return;
    }
    canvas.setPointerCapture(evt.pointerId);
    dragRef.current = { x: evt.clientX, start: view.start, end: view.end, moved: false, mode: "pan" };
    setDragging("pan");
  };

  const handlePointerMove = (evt: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = evt.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const x = evt.clientX - rect.left;
    const y = evt.clientY - rect.top;

    if (dragRef.current && dragRef.current.mode === "pan") {
      const dx = evt.clientX - dragRef.current.x;
      if (Math.abs(dx) > 2) dragRef.current.moved = true;
      const curSpan = dragRef.current.end - dragRef.current.start;
      const delta = -(dx / plotWidth) * curSpan;
      let ns = dragRef.current.start + delta;
      ns = clamp(ns, layout.start, layout.end - curSpan);
      const next = { start: ns, end: ns + curSpan };
      setView(next);
      setHover(null);
      return;
    }

    const item = findItemAt(x, y);
    if (item) setHover({ item, x, y });
    else setHover(null);
  };

  const endDrag = (evt: React.PointerEvent<HTMLCanvasElement>) => {
    if (evt.currentTarget.hasPointerCapture(evt.pointerId)) {
      evt.currentTarget.releasePointerCapture(evt.pointerId);
    }
    dragRef.current = null;
    setDragging(null);
  };

  // Native non-passive wheel listener so ctrl/⌘+wheel zoom can preventDefault().
  const wheelStateRef = useRef({ plotWidth, layout, zoomBy });
  wheelStateRef.current = { plotWidth, layout, zoomBy };

  useEffect(() => {
    const canvas = mainCanvasRef.current;
    if (!canvas) return;
    const onWheel = (evt: WheelEvent) => {
      const state = wheelStateRef.current;
      if (evt.ctrlKey || evt.metaKey) {
        evt.preventDefault();
        const rect = canvas.getBoundingClientRect();
        const x = evt.clientX - rect.left;
        state.zoomBy(evt.deltaY > 0 ? 1.2 : 1 / 1.2, x);
        setHover(null);
      } else if (evt.shiftKey) {
        evt.preventDefault();
        setView((cur) => {
          const curSpan = cur.end - cur.start;
          const delta = (evt.deltaY / state.plotWidth) * curSpan;
          const ns = clamp(cur.start + delta, state.layout.start, state.layout.end - curSpan);
          return { start: ns, end: ns + curSpan };
        });
      }
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [layout.events.length]);

  const handleMiniPointer = (evt: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = evt.currentTarget.getBoundingClientRect();
    const frac = clamp((evt.clientX - rect.left) / rect.width, 0, 1);
    const curSpan = dragRef.current
      ? dragRef.current.end - dragRef.current.start
      : view.end - view.start;
    let ns = layout.start + frac * fullSpan - curSpan / 2;
    ns = clamp(ns, layout.start, layout.end - curSpan);
    setView({ start: ns, end: ns + curSpan });
  };

  if (layout.events.length === 0) {
    return (
      <div className="timeline-empty">
        <div className="timeline-empty-title">No complete trace events found</div>
        <p>
          This JSON does not contain Chrome Trace complete events (<code>ph: "X"</code>). Export a trace
          from TorchTrace with <code>export_trace()</code> or <code>trace_output_path</code>.
        </p>
      </div>
    );
  }

  const windowStartUs = view.start - layout.start;
  const windowEndUs = view.end - layout.start;

  return (
    <div className="timeline" ref={wrapRef}>
      <div className="timeline-toolbar">
        <label className="timeline-search">
          <Search size={14} aria-hidden="true" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Highlight operator…"
            aria-label="Highlight operator by name"
          />
          {query.trim() && (
            <span className="timeline-match-count mono">
              {matchCount}/{layout.events.length}
            </span>
          )}
        </label>

        <div className="timeline-readout mono" aria-live="polite">
          <span>WINDOW</span>
          {formatOffset(windowStartUs, fullSpan)} → {formatOffset(windowEndUs, fullSpan)}
          <span className="timeline-readout-sep">/</span>
          <span>{(((windowEndUs - windowStartUs) / (fullSpan || 1)) * 100).toFixed(0)}%</span>
        </div>

        <div className="timeline-actions">
          <button type="button" className="icon-btn" onClick={() => zoomBy(1 / 1.4)} aria-label="Zoom in" title="Zoom in">
            <Plus size={15} />
          </button>
          <button type="button" className="icon-btn" onClick={() => zoomBy(1.4)} aria-label="Zoom out" title="Zoom out">
            <Minus size={15} />
          </button>
          <button
            type="button"
            className="btn btn-ghost btn-small"
            onClick={() => {
              setView({ start: layout.start, end: layout.end });
              setHover(null);
            }}
          >
            <RotateCcw size={13} /> Fit
          </button>
        </div>
      </div>

      <div className="timeline-stage">
        <canvas
          ref={mainCanvasRef}
          className={`timeline-canvas ${dragging === "pan" ? "is-dragging" : ""}`}
          style={{ width: canvasWidth, height: canvasHeight }}
          aria-label={`Chrome trace timeline with ${layout.events.length} spans. Drag to pan, Ctrl or Command plus scroll to zoom.`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onPointerLeave={() => {
            if (!dragRef.current) setHover(null);
          }}
        />
        {hover && (
          <div
            className="trace-tooltip"
            style={{
              left: clamp(hover.x + 16, 8, Math.max(8, canvasWidth - 280)),
              top: clamp(hover.y + 14, 8, Math.max(8, canvasHeight - 140)),
            }}
          >
            <div className="trace-tooltip-name mono">{hover.item.name}</div>
            <dl>
              <div>
                <dt>Duration</dt>
                <dd className="mono">{formatDuration(hover.item.dur)}</dd>
              </div>
              <div>
                <dt>Start</dt>
                <dd className="mono">+{formatOffset(hover.item.ts - layout.start, fullSpan)}</dd>
              </div>
              <div>
                <dt>Category</dt>
                <dd className="mono">{hover.item.cat || "—"}</dd>
              </div>
              {hover.item.args && "Input Dims" in hover.item.args && (
                <div>
                  <dt>Input dims</dt>
                  <dd className="mono">{JSON.stringify(hover.item.args["Input Dims"])}</dd>
                </div>
              )}
            </dl>
          </div>
        )}
      </div>

      <div className="timeline-mini-wrap">
        <span className="timeline-mini-label mono">OVERVIEW</span>
        <div className="timeline-mini-canvas-wrap" ref={miniWrapRef}>
          <canvas
            ref={miniCanvasRef}
            className="timeline-mini"
            style={{ width: miniWidth, height: 30 }}
            onPointerDown={(evt) => {
              evt.currentTarget.setPointerCapture(evt.pointerId);
              dragRef.current = { x: evt.clientX, start: view.start, end: view.end, moved: true, mode: "mini" };
              setDragging("mini");
              handleMiniPointer(evt);
            }}
            onPointerMove={(evt) => {
              if (dragRef.current?.mode === "mini") handleMiniPointer(evt);
            }}
            onPointerUp={(evt) => {
              if (evt.currentTarget.hasPointerCapture(evt.pointerId)) {
                evt.currentTarget.releasePointerCapture(evt.pointerId);
              }
              dragRef.current = null;
              setDragging(null);
            }}
          />
        </div>
      </div>

      <div className="timeline-hints mono">
        <span>DRAG TO PAN</span>
        <span>CTRL/⌘ + SCROLL TO ZOOM</span>
        <span>SHIFT + SCROLL TO PAN</span>
        <span>CLICK TRACK LABEL TO FRAME IT</span>
        {fileName && <span className="timeline-file">{fileName}</span>}
      </div>
    </div>
  );
}
