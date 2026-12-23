import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { clamp, niceTicks } from "../utils/format";

export function useElementWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);

  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    const update = () => setWidth(Math.round(node.getBoundingClientRect().width));
    update();
    const observer = new ResizeObserver(update);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  return [ref, width];
}

export interface ChartPoint {
  x: number;
  y: number;
}

export interface ChartSeries {
  label: string;
  color: string;
  points: ChartPoint[];
  dashed?: boolean;
  area?: boolean;
  step?: boolean;
  dots?: boolean;
}

export interface LineChartProps {
  series: ChartSeries[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  xDomain?: [number, number];
  yDomain?: [number, number];
  xTicks?: number[];
  yTicks?: number[];
  xFormat?: (value: number) => string;
  yFormat?: (value: number) => string;
  tooltipTitle?: (x: number) => ReactNode;
  tooltipRows?: (matches: Array<{ series: ChartSeries; point: ChartPoint }>) => ReactNode;
  referenceLines?: Array<{ y: number; label?: string; color?: string; dashed?: boolean }>;
  emptyMessage?: string;
  showArea?: boolean;
}

export function LineChart({
  series,
  height = 250,
  xLabel,
  yLabel,
  xDomain,
  yDomain,
  xTicks,
  yTicks,
  xFormat = (v) => v.toFixed(1),
  yFormat = (v) => v.toFixed(1),
  tooltipTitle,
  tooltipRows,
  referenceLines = [],
  emptyMessage = "No samples recorded",
  showArea = false,
}: LineChartProps) {
  const [ref, measured] = useElementWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ x: number; px: number; py: number } | null>(null);
  const gradPrefix = useId().replace(/:/g, "");
  const width = Math.max(measured, 280);
  const margin = { top: 16, right: 18, bottom: xLabel ? 42 : 30, left: 56 };
  const innerW = Math.max(10, width - margin.left - margin.right);
  const innerH = Math.max(10, height - margin.top - margin.bottom);

  const allPoints = useMemo(() => series.flatMap((s) => s.points), [series]);
  const xMinData = allPoints.length ? Math.min(...allPoints.map((p) => p.x)) : 0;
  const xMaxData = allPoints.length ? Math.max(...allPoints.map((p) => p.x)) : 1;
  const yMinData = allPoints.length ? Math.min(...allPoints.map((p) => p.y)) : 0;
  const yMaxData = allPoints.length ? Math.max(...allPoints.map((p) => p.y)) : 1;

  const xLo = xDomain?.[0] ?? (xMinData === xMaxData ? xMinData - 1 : xMinData);
  const xHi = xDomain?.[1] ?? (xMinData === xMaxData ? xMaxData + 1 : xMaxData);
  const yLoBase = yDomain?.[0] ?? Math.min(0, yMinData);
  const yHiBase = yDomain?.[1] ?? yMaxData;

  const xTickValues = useMemo(
    () => (xTicks && xTicks.length ? xTicks : niceTicks(xLo, xHi, 6)),
    [xTicks, xLo, xHi],
  );
  const yTickValues = useMemo(
    () => (yTicks && yTicks.length ? yTicks : niceTicks(yLoBase, yHiBase, 5)),
    [yTicks, yLoBase, yHiBase],
  );

  const yLo = yDomain?.[0] ?? Math.min(yLoBase, yTickValues[0] ?? yLoBase);
  const yHi = yDomain?.[1] ?? Math.max(yHiBase, yTickValues[yTickValues.length - 1] ?? yHiBase);
  const spanX = xHi - xLo || 1;
  const spanY = yHi - yLo || 1;

  const sx = useCallback((x: number) => margin.left + ((x - xLo) / spanX) * innerW, [xLo, spanX, innerW, margin.left]);
  const sy = useCallback((y: number) => margin.top + innerH - ((y - yLo) / spanY) * innerH, [yLo, spanY, innerH, margin.top]);

  const buildPath = (s: ChartSeries): string => {
    const pts = [...s.points].sort((a, b) => a.x - b.x);
    if (pts.length === 0) return "";
    if (pts.length === 1) {
      const p = pts[0];
      return `M ${sx(p.x)} ${sy(p.y)} L ${sx(p.x) + 0.01} ${sy(p.y)}`;
    }
    if (s.step) {
      let d = `M ${sx(pts[0].x)} ${sy(pts[0].y)}`;
      for (let i = 1; i < pts.length; i += 1) {
        d += ` H ${sx(pts[i].x)} V ${sy(pts[i].y)}`;
      }
      return d;
    }
    return pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.x)} ${sy(p.y)}`).join(" ");
  };

  const handleMove = (evt: React.MouseEvent<SVGRectElement>) => {
    const rect = evt.currentTarget.getBoundingClientRect();
    const px = clamp(evt.clientX - rect.left, 0, innerW);
    const dataX = xLo + (px / innerW) * spanX;
    let snapped = dataX;
    let best = Infinity;
    for (const p of allPoints) {
      const dist = Math.abs(p.x - dataX);
      if (dist < best) {
        best = dist;
        snapped = p.x;
      }
    }
    const matches = series.map((s) => {
      let nearest = s.points[0];
      let nearestDist = Infinity;
      for (const p of s.points) {
        const d = Math.abs(p.x - snapped);
        if (d < nearestDist) {
          nearestDist = d;
          nearest = p;
        }
      }
      return nearest ? { series: s, point: nearest } : null;
    });
    const firstY = matches.find((m) => m !== null)?.point.y ?? yLo;
    setHover({ x: snapped, px: sx(snapped), py: sy(firstY) });
  };

  const hoverMatches = useMemo(() => {
    if (!hover) return [];
    return series
      .map((s) => {
        let nearest: ChartPoint | undefined;
        let best = Infinity;
        for (const p of s.points) {
          const d = Math.abs(p.x - hover.x);
          if (d < best) {
            best = d;
            nearest = p;
          }
        }
        return nearest ? { series: s, point: nearest } : null;
      })
      .filter((m): m is { series: ChartSeries; point: ChartPoint } => m !== null);
  }, [hover, series]);

  const tooltipLeft = hover ? clamp(hover.px - 90, 6, Math.max(6, width - 190)) : 0;
  const tooltipTop = hover ? clamp(hover.py - 96, 4, height - 40) : 0;

  if (allPoints.length === 0) {
    return (
      <div className="chart-empty" style={{ height }}>
        <span>{emptyMessage}</span>
      </div>
    );
  }

  return (
    <div className="chart-wrap" ref={ref} style={{ height }}>
      <svg width={width} height={height} role="img" aria-label={yLabel ?? "line chart"}>
        <defs>
          {series.map((s, i) => (
            <linearGradient key={i} id={`${gradPrefix}-area-${i}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={s.color} stopOpacity={0.22} />
              <stop offset="100%" stopColor={s.color} stopOpacity={0.02} />
            </linearGradient>
          ))}
        </defs>

        {/* Horizontal grid + y ticks */}
        {yTickValues.map((tick) => {
          const y = sy(tick);
          if (y < margin.top - 1 || y > margin.top + innerH + 1) return null;
          return (
            <g key={`y-${tick}`}>
              <line
                x1={margin.left}
                x2={margin.left + innerW}
                y1={y}
                y2={y}
                className="chart-grid"
              />
              <text x={margin.left - 9} y={y + 3.5} textAnchor="end" className="chart-tick">
                {yFormat(tick)}
              </text>
            </g>
          );
        })}

        {/* Vertical grid + x ticks */}
        {xTickValues.map((tick) => {
          const x = sx(tick);
          if (x < margin.left - 1 || x > margin.left + innerW + 1) return null;
          return (
            <g key={`x-${tick}`}>
              <line
                x1={x}
                x2={x}
                y1={margin.top}
                y2={margin.top + innerH}
                className="chart-grid chart-grid-vertical"
              />
              <text x={x} y={margin.top + innerH + 17} textAnchor="middle" className="chart-tick">
                {xFormat(tick)}
              </text>
            </g>
          );
        })}

        {/* Reference lines */}
        {referenceLines.map((line, i) => {
          const y = sy(line.y);
          if (y < margin.top || y > margin.top + innerH) return null;
          return (
            <g key={`ref-${i}`}>
              <line
                x1={margin.left}
                x2={margin.left + innerW}
                y1={y}
                y2={y}
                stroke={line.color ?? "#9B9588"}
                strokeDasharray={line.dashed === false ? undefined : "4 4"}
                strokeWidth={1}
              />
              {line.label && (
                <text x={margin.left + innerW - 4} y={y - 5} textAnchor="end" className="chart-ref-label">
                  {line.label}
                </text>
              )}
            </g>
          );
        })}

        {/* Areas */}
        {showArea &&
          series.map((s, i) => {
            const pts = [...s.points].sort((a, b) => a.x - b.x);
            if (pts.length < 2) return null;
            const linePath = buildPath(s);
            const baseY = margin.top + innerH;
            const areaPath = `${linePath} L ${sx(pts[pts.length - 1].x)} ${baseY} L ${sx(pts[0].x)} ${baseY} Z`;
            return <path key={`area-${i}`} d={areaPath} fill={`url(#${gradPrefix}-area-${i})`} stroke="none" />;
          })}

        {/* Series lines */}
        {series.map((s, i) => (
          <g key={`series-${i}`}>
            <path
              d={buildPath(s)}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={s.dashed ? "5 4" : undefined}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
            {(s.dots || s.points.length <= 12) &&
              s.points.map((p, j) => (
                <circle key={j} cx={sx(p.x)} cy={sy(p.y)} r={2.8} fill={s.color} stroke="var(--panel)" strokeWidth={1.2} />
              ))}
          </g>
        ))}

        {/* Hover crosshair */}
        {hover && (
          <g pointerEvents="none">
            <line
              x1={hover.px}
              x2={hover.px}
              y1={margin.top}
              y2={margin.top + innerH}
              stroke="#2B3238"
              strokeWidth={1}
              strokeDasharray="3 3"
            />
            {hoverMatches.map(({ series: s, point }) => (
              <circle
                key={s.label}
                cx={sx(point.x)}
                cy={sy(point.y)}
                r={4.5}
                fill={s.color}
                stroke="var(--panel)"
                strokeWidth={2}
              />
            ))}
          </g>
        )}

        {/* Axes */}
        <line x1={margin.left} x2={margin.left} y1={margin.top} y2={margin.top + innerH} className="chart-axis" />
        <line
          x1={margin.left}
          x2={margin.left + innerW}
          y1={margin.top + innerH}
          y2={margin.top + innerH}
          className="chart-axis"
        />

        {(xLabel || yLabel) && (
          <g>
            {xLabel && (
              <text x={margin.left + innerW / 2} y={height - 5} textAnchor="middle" className="chart-axis-label">
                {xLabel}
              </text>
            )}
            {yLabel && (
              <text
                transform={`translate(13 ${margin.top + innerH / 2}) rotate(-90)`}
                textAnchor="middle"
                className="chart-axis-label"
              >
                {yLabel}
              </text>
            )}
          </g>
        )}

        {/* Hover capture */}
        <rect
          x={margin.left}
          y={margin.top}
          width={innerW}
          height={innerH}
          fill="transparent"
          onMouseMove={handleMove}
          onMouseLeave={() => setHover(null)}
        />
      </svg>

      {hover && (
        <div className="chart-tooltip" style={{ left: tooltipLeft, top: tooltipTop }}>
          <div className="chart-tooltip-title">
            {tooltipTitle ? tooltipTitle(hover.x) : xFormat(hover.x)}
          </div>
          {tooltipRows ? (
            tooltipRows(hoverMatches)
          ) : (
            hoverMatches.map(({ series: s, point }) => (
              <div key={s.label} className="chart-tooltip-row">
                <span className="chart-tooltip-key">
                  <i style={{ background: s.color }} />
                  {s.label}
                </span>
                <span className="mono">{yFormat(point.y)}</span>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}

export interface BarDatum {
  label: string;
  value: number | null;
  display?: string;
  color?: string;
  highlight?: boolean;
  sublabel?: string;
}

export interface BarChartProps {
  data: BarDatum[];
  height?: number;
  yLabel?: string;
  xLabel?: string;
  formatValue?: (v: number) => string;
  emptyMessage?: string;
  color?: string;
}

export function BarChart({
  data,
  height = 250,
  yLabel,
  xLabel,
  formatValue = (v) => v.toFixed(1),
  emptyMessage = "No data",
  color = "#1F5F86",
}: BarChartProps) {
  const [ref, measured] = useElementWidth<HTMLDivElement>();
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const width = Math.max(measured, 280);
  const margin = { top: 22, right: 16, bottom: xLabel ? 44 : 36, left: 56 };
  const innerW = Math.max(10, width - margin.left - margin.right);
  const innerH = Math.max(10, height - margin.top - margin.bottom);

  const values = data.map((d) => d.value ?? 0);
  const maxVal = Math.max(...values, 1);
  const ticks = useMemo(() => niceTicks(0, maxVal * 1.08, 5), [maxVal]);
  const yMax = ticks[ticks.length - 1] || 1;
  const sy = (v: number) => margin.top + innerH - (v / yMax) * innerH;
  const slot = innerW / Math.max(1, data.length);
  const barWidth = Math.min(64, Math.max(14, slot * 0.48));

  if (data.length === 0) {
    return (
      <div className="chart-empty" style={{ height }}>
        <span>{emptyMessage}</span>
      </div>
    );
  }

  return (
    <div className="chart-wrap" ref={ref} style={{ height }}>
      <svg width={width} height={height} role="img" aria-label={yLabel ?? "bar chart"}>
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1={margin.left} x2={margin.left + innerW} y1={sy(tick)} y2={sy(tick)} className="chart-grid" />
            <text x={margin.left - 9} y={sy(tick) + 3.5} textAnchor="end" className="chart-tick">
              {formatValue(tick)}
            </text>
          </g>
        ))}
        {data.map((d, i) => {
          const cx = margin.left + slot * i + slot / 2;
          const val = d.value;
          const y = sy(val ?? 0);
          const barH = Math.max(0, margin.top + innerH - y);
          const fill = d.color ?? color;
          return (
            <g
              key={`${d.label}-${i}`}
              onMouseEnter={() => setHoverIndex(i)}
              onMouseLeave={() => setHoverIndex(null)}
            >
              <rect
                x={cx - slot / 2}
                y={margin.top}
                width={slot}
                height={innerH}
                fill={hoverIndex === i ? "rgba(22,26,29,0.035)" : "transparent"}
              />
              {val !== null && (
                <rect
                  x={cx - barWidth / 2}
                  y={y}
                  width={barWidth}
                  height={barH}
                  fill={fill}
                  opacity={d.highlight === false ? 0.72 : 1}
                  rx={1}
                />
              )}
              {val !== null && (
                <text x={cx} y={y - 7} textAnchor="middle" className="chart-bar-value">
                  {d.display ?? formatValue(val)}
                </text>
              )}
              <text x={cx} y={margin.top + innerH + 18} textAnchor="middle" className="chart-tick chart-tick-strong">
                {d.label}
              </text>
              {d.sublabel && (
                <text x={cx} y={margin.top + innerH + 31} textAnchor="middle" className="chart-tick">
                  {d.sublabel}
                </text>
              )}
            </g>
          );
        })}
        <line
          x1={margin.left}
          x2={margin.left + innerW}
          y1={margin.top + innerH}
          y2={margin.top + innerH}
          className="chart-axis"
        />
        <line x1={margin.left} x2={margin.left} y1={margin.top} y2={margin.top + innerH} className="chart-axis" />
        {xLabel && (
          <text x={margin.left + innerW / 2} y={height - 5} textAnchor="middle" className="chart-axis-label">
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text
            transform={`translate(13 ${margin.top + innerH / 2}) rotate(-90)`}
            textAnchor="middle"
            className="chart-axis-label"
          >
            {yLabel}
          </text>
        )}
      </svg>
      {hoverIndex !== null && data[hoverIndex] && (
        <div
          className="chart-tooltip"
          style={{
            left: clamp(margin.left + slot * hoverIndex + slot / 2 - 78, 4, Math.max(4, width - 170)),
            top: Math.max(4, sy(data[hoverIndex].value ?? 0) - 74),
          }}
        >
          <div className="chart-tooltip-title">{data[hoverIndex].label}</div>
          <div className="chart-tooltip-row">
            <span className="chart-tooltip-key">{yLabel ?? "Value"}</span>
            <span className="mono">
              {data[hoverIndex].value !== null
                ? data[hoverIndex].display ?? formatValue(data[hoverIndex].value as number)
                : "N/A"}
            </span>
          </div>
          {data[hoverIndex].sublabel && (
            <div className="chart-tooltip-note">{data[hoverIndex].sublabel}</div>
          )}
        </div>
      )}
    </div>
  );
}

export interface ScatterPoint {
  x: number;
  y: number;
  color?: string;
  label?: string;
  meta?: Array<{ label: string; value: string }>;
}

export interface ScatterChartProps {
  points: ScatterPoint[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  yFormat?: (v: number) => string;
  xFormat?: (v: number) => string;
  referenceLines?: Array<{ y: number; label?: string; color?: string }>;
  emptyMessage?: string;
}

export function ScatterChart({
  points,
  height = 250,
  xLabel,
  yLabel,
  yFormat = (v) => v.toFixed(0),
  xFormat = (v) => v.toFixed(0),
  referenceLines = [],
  emptyMessage = "No request samples recorded",
}: ScatterChartProps) {
  const [ref, measured] = useElementWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const width = Math.max(measured, 280);
  const margin = { top: 16, right: 18, bottom: xLabel ? 42 : 30, left: 56 };
  const innerW = Math.max(10, width - margin.left - margin.right);
  const innerH = Math.max(10, height - margin.top - margin.bottom);

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const xMin = xs.length ? Math.min(...xs) : 0;
  const xMax = xs.length ? Math.max(...xs) : 1;
  const xLo = xMin === xMax ? xMin - 1 : Math.min(xMin, 0.5);
  const xHi = xMax === xMin ? xMax + 1 : xMax + 0.5;
  const yMaxData = ys.length ? Math.max(...ys) : 1;
  const yTicks = useMemo(() => niceTicks(0, yMaxData * 1.08, 5), [yMaxData]);
  const yHi = yTicks[yTicks.length - 1] || 1;
  const xTickValues = useMemo(() => niceTicks(xLo, xHi, 6), [xLo, xHi]);

  const sx = (x: number) => margin.left + ((x - xLo) / (xHi - xLo || 1)) * innerW;
  const sy = (y: number) => margin.top + innerH - (y / yHi) * innerH;

  if (points.length === 0) {
    return (
      <div className="chart-empty" style={{ height }}>
        <span>{emptyMessage}</span>
      </div>
    );
  }

  const hovered = hover !== null ? points[hover] : null;

  return (
    <div className="chart-wrap" ref={ref} style={{ height }}>
      <svg width={width} height={height} role="img" aria-label={yLabel ?? "scatter chart"}>
        {yTicks.map((tick) => (
          <g key={tick}>
            <line x1={margin.left} x2={margin.left + innerW} y1={sy(tick)} y2={sy(tick)} className="chart-grid" />
            <text x={margin.left - 9} y={sy(tick) + 3.5} textAnchor="end" className="chart-tick">
              {yFormat(tick)}
            </text>
          </g>
        ))}
        {xTickValues.map((tick) => {
          const x = sx(tick);
          if (x < margin.left - 1 || x > margin.left + innerW + 1) return null;
          return (
            <g key={tick}>
              <line x1={x} x2={x} y1={margin.top} y2={margin.top + innerH} className="chart-grid chart-grid-vertical" />
              <text x={x} y={margin.top + innerH + 17} textAnchor="middle" className="chart-tick">
                {xFormat(tick)}
              </text>
            </g>
          );
        })}
        {referenceLines.map((line, i) => {
          const y = sy(line.y);
          if (y < margin.top || y > margin.top + innerH) return null;
          return (
            <g key={i}>
              <line
                x1={margin.left}
                x2={margin.left + innerW}
                y1={y}
                y2={y}
                stroke={line.color ?? "#9B9588"}
                strokeDasharray="4 4"
                strokeWidth={1}
              />
              {line.label && (
                <text x={margin.left + 5} y={y - 5} className="chart-ref-label" textAnchor="start">
                  {line.label}
                </text>
              )}
            </g>
          );
        })}
        {points.map((p, i) => (
          <circle
            key={i}
            cx={sx(p.x)}
            cy={sy(p.y)}
            r={hover === i ? 5.5 : 3.6}
            fill={p.color ?? "#1F5F86"}
            stroke="var(--panel)"
            strokeWidth={hover === i ? 2 : 1}
            opacity={hover === null || hover === i ? 1 : 0.55}
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover((cur) => (cur === i ? null : cur))}
            style={{ cursor: "pointer" }}
          />
        ))}
        <line x1={margin.left} x2={margin.left} y1={margin.top} y2={margin.top + innerH} className="chart-axis" />
        <line
          x1={margin.left}
          x2={margin.left + innerW}
          y1={margin.top + innerH}
          y2={margin.top + innerH}
          className="chart-axis"
        />
        {xLabel && (
          <text x={margin.left + innerW / 2} y={height - 5} textAnchor="middle" className="chart-axis-label">
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text
            transform={`translate(13 ${margin.top + innerH / 2}) rotate(-90)`}
            textAnchor="middle"
            className="chart-axis-label"
          >
            {yLabel}
          </text>
        )}
      </svg>
      {hovered && (
        <div
          className="chart-tooltip"
          style={{
            left: clamp(sx(hovered.x) - 84, 4, Math.max(4, width - 190)),
            top: clamp(sy(hovered.y) - 108, 4, height - 40),
          }}
        >
          <div className="chart-tooltip-title">{hovered.label ?? `Sample ${hovered.x}`}</div>
          {hovered.meta?.map((m) => (
            <div key={m.label} className="chart-tooltip-row">
              <span className="chart-tooltip-key">{m.label}</span>
              <span className="mono">{m.value}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export interface HBarItem {
  label: string;
  value: number;
  display: string;
  sublabel?: string;
  color?: string;
  meta?: string;
}

export function HBarList({ items, max, mono = true }: { items: HBarItem[]; max?: number; mono?: boolean }) {
  const maxVal = max ?? Math.max(...items.map((i) => i.value), 1);
  if (items.length === 0) return <div className="empty-inline">No entries recorded.</div>;
  return (
    <div className="hbar-list">
      {items.map((item, index) => (
        <div className="hbar-row" key={`${item.label}-${index}`}>
          <div className="hbar-label-row">
            <span className={`hbar-label ${mono ? "mono" : ""}`} title={item.label}>
              {item.label}
            </span>
            <span className="hbar-value mono">{item.display}</span>
          </div>
          <div className="hbar-track" aria-hidden="true">
            <div
              className="hbar-fill"
              style={{
                width: `${clamp((item.value / (maxVal || 1)) * 100, 0.5, 100)}%`,
                background: item.color ?? "#1F5F86",
              }}
            />
          </div>
          {(item.sublabel || item.meta) && (
            <div className="hbar-sub">
              {item.sublabel && <span>{item.sublabel}</span>}
              {item.meta && <span className="mono">{item.meta}</span>}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

export function useOutsideClose(onClose: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const handler = (evt: MouseEvent) => {
      if (ref.current && !ref.current.contains(evt.target as Node)) onClose();
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [onClose]);
  return ref;
}
