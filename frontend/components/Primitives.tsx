"use client";

import { useState, type ReactNode } from "react";

export function Chip({
  tone,
  dot = false,
  children,
}: {
  tone?: "ok" | "bad" | "warn" | "par" | "seq";
  dot?: boolean;
  children: ReactNode;
}) {
  return (
    <span className="chip" data-tone={tone}>
      {dot && <span className="dot" />}
      {children}
    </span>
  );
}

export function Metric({ value, label }: { value: ReactNode; label: string }) {
  return (
    <div className="metric">
      <div className="metric-value">{value}</div>
      <div className="metric-label">{label}</div>
    </div>
  );
}

export function Callout({
  tone,
  title,
  children,
}: {
  tone?: "warn" | "bad" | "info";
  title?: string;
  children: ReactNode;
}) {
  return (
    <div className="callout" data-tone={tone}>
      {title && <div className="callout-title">{title}</div>}
      <div>{children}</div>
    </div>
  );
}

export function Fold({ summary, children, open = false }: { summary: string; children: ReactNode; open?: boolean }) {
  return (
    <details className="fold" open={open}>
      <summary>{summary}</summary>
      <div style={{ marginTop: 6 }}>{children}</div>
    </details>
  );
}

export function CopyButton({ value, label = "copy as json" }: { value: unknown; label?: string }) {
  const [state, setState] = useState<"idle" | "done" | "failed">("idle");
  return (
    <button
      className="tiny"
      onClick={async () => {
        const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
        try {
          await navigator.clipboard.writeText(text);
          setState("done");
        } catch {
          // Clipboard permission can be denied; say so rather than fake success.
          setState("failed");
        }
        setTimeout(() => setState("idle"), 1800);
      }}
    >
      {state === "done" ? "copied ✓" : state === "failed" ? "copy blocked" : label}
    </button>
  );
}

/** Percentages, tokens and counts all read as measurements, so: tabular, terse. */
export function pct(value: number | null | undefined): string {
  return value === null || value === undefined ? "n/a" : `${Math.round(value * 100)}%`;
}

export function num(value: number | null | undefined): string {
  return value === null || value === undefined ? "n/a" : Math.round(value).toLocaleString();
}
