import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";

export const CHART_FONT_SANS = '"Inter Variable", Inter, system-ui, sans-serif';
export const CHART_FONT_MONO = '"JetBrains Mono Variable", ui-monospace, Consolas, monospace';

/** Perceptually distinct high-luminance dark-mode series palette (>= 6.4:1 contrast vs #0f172a). */
export const CHART_PALETTE = [
  "#22d3ee", // cyan
  "#fbbf24", // amber
  "#f472b6", // pink
  "#34d399", // emerald
  "#a78bfa", // violet
  "#fb923c", // orange
  "#60a5fa", // blue
  "#f87171", // rose-red
  "#a3e635", // lime
  "#e879f9", // fuchsia
];

export interface ChartLegendItem {
  /** Must match ECharts `series.name` so toggling updates visibility. */
  name: string;
  label?: string;
  shortLabel?: string;
  color: string;
  kind?: "line" | "dashed" | "dotted" | "band" | "bar";
}

export interface ChartResponsiveCtx {
  width: number;
  /** True when chart container width < 400px (phones 320px-430px inside padded cards). */
  isNarrow: boolean;
  /** True when chart container width < 640px. */
  isCompact: boolean;
}

interface BaseLayoutParams {
  showLegend?: boolean;
  left?: number;
  right?: number;
  top?: number;
  bottom?: number;
}

/**
 * Shared ECharts layout preset. Legends are rendered as accessible, zero-horizontal-scroll HTML
 * flex-wrap pills in `ChartShell` above the canvas while ECharts' internal `LegendModel` stays
 * hidden (`show: false`) to manage series selection cleanly.
 */
export function buildBaseChartLayout({
  left = 8,
  right = 12,
  top = 24,
  bottom = 30,
}: BaseLayoutParams = {}) {
  return {
    backgroundColor: "transparent",
    animationDuration: 220,
    textStyle: {
      fontFamily: CHART_FONT_SANS,
      color: "#cbd5e1",
    },
    legend: {
      show: false,
    },
    grid: {
      left,
      right,
      top,
      bottom,
      containLabel: true,
    },
  };
}

export const SHARED_TOOLTIP_STYLE = {
  confine: true,
  triggerOn: "mousemove|click" as const,
  backgroundColor: "rgba(15, 23, 42, 0.97)",
  borderColor: "#475569",
  borderWidth: 1,
  textStyle: {
    color: "#f1f5f9",
    fontSize: 12,
    fontFamily: CHART_FONT_SANS,
  },
  extraCssText:
    "max-width: min(280px, calc(100vw - 24px)); white-space: normal; word-break: break-word; font-variant-numeric: tabular-nums lining-nums; box-shadow: 0 10px 24px rgba(0,0,0,0.45);",
};

export const SHARED_Y_AXIS_NAME_STYLE = {
  color: "#94a3b8",
  fontSize: 11,
  fontFamily: CHART_FONT_SANS,
  padding: 0,
};

export const SHARED_AXIS_LABEL_STYLE = {
  color: "#cbd5e1",
  fontSize: 11,
  fontFamily: CHART_FONT_MONO,
};

export const SHARED_SPLIT_LINE_STYLE = {
  lineStyle: { color: "rgba(148, 163, 184, 0.16)" },
};

export const SHARED_AXIS_LINE_STYLE = {
  lineStyle: { color: "#475569" },
};

interface ChartShellProps {
  title: string;
  subtitle?: string;
  height?: number;
  /** When true, uses exact `height` px instead of responsive `clamp(248px, 64vw, height)`. */
  fixedHeight?: boolean;
  /** Optional explicit legend items. When omitted, auto-derived if `series.length > 1` unless `hideLegend` is true. */
  legendItems?: ChartLegendItem[];
  hideLegend?: boolean;
  option: echarts.EChartsOption | ((ctx: ChartResponsiveCtx) => echarts.EChartsOption);
  onDataClick?: (params: unknown) => void;
}

function autoDeriveLegendItems(opt: echarts.EChartsOption): ChartLegendItem[] {
  const rawSeries = Array.isArray(opt.series)
    ? opt.series
    : opt.series
      ? [opt.series]
      : [];
  const named = rawSeries.filter(
    (s): s is echarts.SeriesOption & { name: string } =>
      Boolean(s && typeof s.name === "string" && s.name.length > 0 && !s.name.startsWith("_")),
  );
  if (named.length <= 1) return [];

  return named.map((s, idx) => {
    const rec = s as unknown as Record<string, unknown>;
    const itemStyle = rec.itemStyle as { color?: unknown } | undefined;
    const lineStyle = rec.lineStyle as { color?: unknown; type?: unknown } | undefined;
    const color =
      (typeof itemStyle?.color === "string" && itemStyle.color) ||
      (typeof lineStyle?.color === "string" && lineStyle.color) ||
      CHART_PALETTE[idx % CHART_PALETTE.length];
    const lineType = lineStyle?.type;
    const kind: ChartLegendItem["kind"] =
      s.type === "bar"
        ? "bar"
        : s.type === "custom"
          ? "band"
          : lineType === "dashed"
            ? "dashed"
            : lineType === "dotted"
              ? "dotted"
              : "line";
    return {
      name: s.name,
      color,
      kind,
    };
  });
}

function LegendSwatch({ item }: { item: ChartLegendItem }) {
  const kind = item.kind ?? "line";
  if (kind === "band") {
    return (
      <span
        className="inline-block h-2.5 w-3.5 shrink-0 rounded-xs border border-white/25"
        style={{ backgroundColor: item.color }}
      />
    );
  }
  if (kind === "bar") {
    return (
      <span
        className="inline-block h-2.5 w-2.5 shrink-0 rounded-xs"
        style={{ backgroundColor: item.color }}
      />
    );
  }
  if (kind === "dashed") {
    return (
      <span
        className="inline-block w-3.5 shrink-0 border-t-2 border-dashed"
        style={{ borderColor: item.color }}
      />
    );
  }
  if (kind === "dotted") {
    return (
      <span
        className="inline-block w-3.5 shrink-0 border-t-2 border-dotted"
        style={{ borderColor: item.color }}
      />
    );
  }
  return (
    <span
      className="inline-block h-0.5 w-3.5 shrink-0 rounded-full"
      style={{ backgroundColor: item.color }}
    />
  );
}

/**
 * Reusable EconWatch ECharts container with HTML title/subtitle header, zero-scroll HTML flex-wrap
 * interactive legend pills (dispatching `legendToggleSelect` so `dataZoom` state is preserved),
 * responsive container width measurement, and HiDPI ResizeObserver auto-fit.
 */
export function ChartShell({
  title,
  subtitle,
  height = 380,
  fixedHeight = false,
  legendItems,
  hideLegend = false,
  option,
  onDataClick,
}: ChartShellProps) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const onClickRef = useRef<((params: unknown) => void) | undefined>(onDataClick);
  onClickRef.current = onDataClick;

  const [containerWidth, setContainerWidth] = useState<number>(() =>
    typeof window !== "undefined" ? Math.max(260, window.innerWidth - 56) : 760,
  );
  const [hiddenMap, setHiddenMap] = useState<Record<string, boolean>>({});
  const [expandedLegend, setExpandedLegend] = useState(false);
  const hiddenMapRef = useRef(hiddenMap);
  hiddenMapRef.current = hiddenMap;

  const ctx = useMemo<ChartResponsiveCtx>(
    () => ({
      width: containerWidth,
      isNarrow: containerWidth < 400,
      isCompact: containerWidth < 640,
    }),
    [containerWidth],
  );

  const resolvedOption = useMemo<echarts.EChartsOption>(
    () => (typeof option === "function" ? option(ctx) : option),
    [option, ctx],
  );

  const items = useMemo<ChartLegendItem[]>(() => {
    if (hideLegend) return [];
    if (legendItems) return legendItems;
    return autoDeriveLegendItems(resolvedOption);
  }, [hideLegend, legendItems, resolvedOption]);

  // Prune/reset hiddenMap whenever series composition changes so newly added or promoted primary series never start hidden
  const itemsSignature = useMemo(() => items.map((i) => `${i.name}:${i.kind ?? ""}`).join("|"), [items]);
  const prevSigRef = useRef(itemsSignature);
  if (prevSigRef.current !== itemsSignature) {
    prevSigRef.current = itemsSignature;
    if (Object.keys(hiddenMap).length > 0) {
      setHiddenMap({});
    }
  }

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    if (!chartRef.current) {
      const dpr = typeof window !== "undefined" ? Math.max(window.devicePixelRatio || 1, 2) : 2;
      const inst = echarts.init(el, undefined, {
        renderer: "canvas",
        devicePixelRatio: dpr,
      });
      inst.on("click", (params) => {
        onClickRef.current?.(params);
      });
      chartRef.current = inst;
    }

    const curHidden = hiddenMapRef.current;
    const selected: Record<string, boolean> = {};
    for (const it of items) {
      selected[it.name] = !curHidden[it.name];
    }
    const baseLegend =
      resolvedOption.legend && !Array.isArray(resolvedOption.legend)
        ? resolvedOption.legend
        : {};
    const nextOption: echarts.EChartsOption =
      items.length > 0
        ? {
            ...resolvedOption,
            legend: {
              ...baseLegend,
              show: false,
              data: items.map((i) => i.name),
              selected,
            },
          }
        : resolvedOption;

    chartRef.current.setOption(nextOption, true);
  }, [resolvedOption, items]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const measure = () => {
      const w = Math.round(el.getBoundingClientRect().width);
      if (w > 0) {
        setContainerWidth((prev) => (Math.abs(prev - w) >= 4 ? w : prev));
      }
      chartRef.current?.resize();
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => {
      ro.disconnect();
      chartRef.current?.dispose();
      chartRef.current = null;
    };
  }, []);

  const toggleLegendSeries = (name: string) => {
    setHiddenMap((prev) => ({
      ...prev,
      [name]: !prev[name],
    }));
    chartRef.current?.dispatchAction({
      type: "legendToggleSelect",
      name,
    });
  };

  const maxCollapsed = 8;
  const hasHiddenInTail =
    items.length > maxCollapsed &&
    items.slice(maxCollapsed - 1).some((it) => Boolean(hiddenMap[it.name]));
  const visibleLegendItems =
    items.length > maxCollapsed && !expandedLegend && !hasHiddenInTail
      ? items.slice(0, maxCollapsed - 1)
      : items;
  const hiddenOverflowCount = items.length - visibleLegendItems.length;

  return (
    <div ref={wrapperRef} className="w-full max-w-full min-w-0">
      <div className="mb-2 min-w-0 px-0.5">
        <div className="text-sm font-semibold leading-snug break-words text-slate-50">
          {title}
        </div>
        {subtitle && (
          <div
            title={subtitle}
            className="mt-0.5 line-clamp-2 text-xs leading-snug break-words text-slate-300 sm:line-clamp-none"
          >
            {subtitle}
          </div>
        )}
      </div>

      {items.length > 0 && (
        <div
          role="group"
          aria-label="Chart series legend"
          className="mb-1.5 flex min-w-0 flex-wrap items-center gap-1.5 px-0.5"
        >
          {visibleLegendItems.map((it) => {
            const isHidden = Boolean(hiddenMap[it.name]);
            const displayText =
              ctx.isNarrow && it.shortLabel ? it.shortLabel : (it.label ?? it.name);
            return (
              <button
                key={it.name}
                type="button"
                aria-pressed={!isHidden}
                title={it.label ?? it.name}
                onClick={() => toggleLegendSeries(it.name)}
                className={`inline-flex min-h-6 max-w-full min-w-0 items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium transition ${
                  isHidden
                    ? "border-slate-800 bg-slate-950/60 text-slate-500 line-through opacity-60"
                    : "border-slate-700/80 bg-slate-950/90 text-slate-200 hover:border-slate-500 hover:text-white"
                }`}
              >
                <LegendSwatch item={it} />
                <span className="truncate">{displayText}</span>
              </button>
            );
          })}
          {items.length > maxCollapsed && !hasHiddenInTail && (
            <button
              type="button"
              onClick={() => setExpandedLegend((v) => !v)}
              className="inline-flex min-h-6 items-center rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/25"
            >
              {expandedLegend ? "Less" : `+${hiddenOverflowCount} more`}
            </button>
          )}
        </div>
      )}

      <div
        ref={containerRef}
        className="relative w-full overflow-hidden"
        style={{
          height: fixedHeight ? `${height}px` : `clamp(248px, 64vw, ${height}px)`,
          width: "100%",
        }}
      />
    </div>
  );
}
