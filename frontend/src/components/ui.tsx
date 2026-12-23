import type { ReactNode } from "react";
import { ChevronDown } from "lucide-react";

export function Panel({
  eyebrow,
  title,
  actions,
  children,
  className = "",
  flush = false,
}: {
  eyebrow?: string;
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  flush?: boolean;
}) {
  return (
    <section className={`panel ${flush ? "panel-flush" : ""} ${className}`}>
      {(title || eyebrow || actions) && (
        <header className="panel-head">
          <div className="panel-heading">
            {eyebrow && <div className="panel-eyebrow mono">{eyebrow}</div>}
            {title && <h2 className="panel-title">{title}</h2>}
          </div>
          {actions && <div className="panel-actions">{actions}</div>}
        </header>
      )}
      <div className={flush ? "panel-body-flush" : "panel-body"}>{children}</div>
    </section>
  );
}

export function PageHeader({
  eyebrow,
  title,
  description,
  children,
}: {
  eyebrow: string;
  title: string;
  description: ReactNode;
  children?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div className="page-header-text">
        <div className="eyebrow mono">
          <span className="eyebrow-mark" aria-hidden="true" />
          {eyebrow}
        </div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {children && <div className="page-header-controls">{children}</div>}
    </header>
  );
}

export function Readout({
  label,
  value,
  unit,
  sub,
  accent,
  className = "",
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  sub?: ReactNode;
  accent?: string;
  className?: string;
}) {
  return (
    <div className={`readout ${className}`} style={accent ? { borderTopColor: accent } : undefined}>
      <div className="readout-label mono">{label}</div>
      <div className="readout-value mono">
        {value}
        {unit && <span className="readout-unit">{unit}</span>}
      </div>
      {sub && <div className="readout-sub">{sub}</div>}
    </div>
  );
}

export interface SelectOption {
  value: string;
  label: string;
}

export function Select({
  label,
  value,
  onChange,
  options,
  id,
  minWidth,
}: {
  label?: string;
  value: string;
  onChange: (value: string) => void;
  options: SelectOption[];
  id?: string;
  minWidth?: number;
}) {
  return (
    <label className="select-field" htmlFor={id} style={minWidth ? { minWidth } : undefined}>
      {label && <span className="select-label mono">{label}</span>}
      <span className="select-control">
        <select
          id={id}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          disabled={options.length === 0}
        >
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
        <ChevronDown size={14} aria-hidden="true" />
      </span>
    </label>
  );
}

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  count?: number;
  icon?: ReactNode;
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: Array<SegmentOption<T>>;
  value: T;
  onChange: (value: T) => void;
  ariaLabel?: string;
}) {
  return (
    <div className="segmented" role="tablist" aria-label={ariaLabel}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          role="tab"
          aria-selected={value === option.value}
          className={value === option.value ? "is-active" : ""}
          onClick={() => onChange(option.value)}
        >
          {option.icon}
          {option.label}
          {option.count !== undefined && <span className="segmented-count mono">{option.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function ChannelLegend({
  items,
  className = "",
}: {
  items: Array<{ label: string; color: string; channel?: string; dashed?: boolean }>;
  className?: string;
}) {
  return (
    <div className={`legend ${className}`}>
      {items.map((item) => (
        <span className="legend-item" key={item.label}>
          <i
            className={item.dashed ? "legend-swatch is-dashed" : "legend-swatch"}
            style={{ background: item.color, borderColor: item.color }}
          />
          {item.channel && <span className="legend-channel mono">{item.channel}</span>}
          <span>{item.label}</span>
        </span>
      ))}
    </div>
  );
}

export function Chip({
  label,
  value,
  tone = "neutral",
}: {
  label?: string;
  value: ReactNode;
  tone?: "neutral" | "good" | "warn" | "bad" | "signal" | "blue";
}) {
  return (
    <span className={`chip chip-${tone}`}>
      {label && <span className="chip-label mono">{label}</span>}
      <span className="chip-value">{value}</span>
    </span>
  );
}

export function EmptyState({
  icon,
  title,
  children,
  action,
}: {
  icon?: ReactNode;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="empty-state">
      {icon && <div className="empty-icon">{icon}</div>}
      <div className="empty-title">{title}</div>
      {children && <div className="empty-body">{children}</div>}
      {action && <div className="empty-action">{action}</div>}
    </div>
  );
}
