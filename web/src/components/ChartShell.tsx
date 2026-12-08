import { useEffect, useRef } from "react";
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

interface BaseLayoutParams {
  showLegend?: boolean;
  left?: number;
  right?: number;
  bottom?: number;
}

/**
 * Shared ECharts layout preset preventing title/legend/yAxis overlaps across all EconWatch charts.
 * Titles and subtitles are ALWAYS rendered in HTML via `ChartShell` above the canvas.
 */
export function buildBaseChartLayout({
  showLegend = true,
  left = 14,
  right = 16,
  bottom = 36,
}: BaseLayoutParams = {}) {
  return {
    backgroundColor: "transparent",
    animationDuration: 220,
    textStyle: {
      fontFamily: CHART_FONT_SANS,
      color: "#cbd5e1",
    },
    legend: {
      show: showLegend,
      type: "scroll" as const,
      top: 4,
      left: 6,
      right: 6,
      textStyle: {
        color: "#e2e8f0",
        fontSize: 11,
        fontFamily: CHART_FONT_SANS,
      },
      pageTextStyle: { color: "#cbd5e1", fontSize: 11 },
      pageIconColor: "#22d3ee",
      pageIconInactiveColor: "#64748b",
      itemWidth: 14,
      itemHeight: 8,
      itemGap: 14,
    },
    grid: {
      left,
      right,
      top: showLegend ? 48 : 30,
      bottom,
      containLabel: true,
    },
  };
}

export const SHARED_TOOLTIP_STYLE = {
  confine: true,
  backgroundColor: "rgba(15, 23, 42, 0.97)",
  borderColor: "#475569",
  borderWidth: 1,
  textStyle: {
    color: "#f1f5f9",
    fontSize: 12,
    fontFamily: CHART_FONT_SANS,
  },
  extraCssText: "font-variant-numeric: tabular-nums lining-nums; box-shadow: 0 10px 24px rgba(0,0,0,0.45);",
};

export const SHARED_Y_AXIS_NAME_STYLE = {
  color: "#94a3b8",
  fontSize: 11,
  fontFamily: CHART_FONT_SANS,
  padding: [0, 0, 0, 6],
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
  option: echarts.EChartsOption;
}

/**
 * Reusable EconWatch ECharts container with HTML title/subtitle header, crisp HiDPI rendering,
 * and ResizeObserver auto-fit.
 */
export function ChartShell({ title, subtitle, height = 380, option }: ChartShellProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    if (!chartRef.current) {
      const dpr = typeof window !== "undefined" ? Math.max(window.devicePixelRatio || 1, 2) : 2;
      chartRef.current = echarts.init(el, undefined, {
        renderer: "canvas",
        devicePixelRatio: dpr,
      });
    }
    chartRef.current.setOption(option, true);
  }, [option]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      chartRef.current?.resize();
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      chartRef.current?.dispose();
      chartRef.current = null;
    };
  }, []);

  return (
    <div className="w-full">
      <div className="mb-2 px-1">
        <div className="text-sm font-semibold leading-snug text-slate-50">{title}</div>
        {subtitle && (
          <div className="mt-0.5 text-xs leading-snug text-slate-300">{subtitle}</div>
        )}
      </div>
      <div ref={containerRef} style={{ height: `${height}px`, width: "100%" }} />
    </div>
  );
}
