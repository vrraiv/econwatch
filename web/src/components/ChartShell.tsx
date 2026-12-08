import { useEffect, useRef } from "react";
import * as echarts from "echarts";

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
  left = 56,
  right = 22,
  bottom = 36,
}: BaseLayoutParams = {}) {
  return {
    backgroundColor: "transparent",
    animationDuration: 220,
    legend: {
      show: showLegend,
      type: "scroll" as const,
      top: 4,
      left: 8,
      right: 8,
      textStyle: { color: "#cbd5e1", fontSize: 11 },
      pageTextStyle: { color: "#94a3b8" },
      pageIconColor: "#22d3ee",
      pageIconInactiveColor: "#475569",
      itemWidth: 14,
      itemHeight: 8,
      itemGap: 14,
    },
    grid: {
      left,
      right,
      top: showLegend ? 48 : 30,
      bottom,
    },
  };
}

export const SHARED_TOOLTIP_STYLE = {
  backgroundColor: "rgba(15, 23, 42, 0.96)",
  borderColor: "#334155",
  textStyle: { color: "#e2e8f0", fontSize: 12 },
};

export const SHARED_Y_AXIS_NAME_STYLE = {
  color: "#64748b",
  fontSize: 10,
  padding: [0, 0, 0, 8],
};

interface ChartShellProps {
  title: string;
  subtitle?: string;
  height?: number;
  option: echarts.EChartsOption;
}

/**
 * Reusable EconWatch ECharts container with HTML title/subtitle header and ResizeObserver auto-fit.
 */
export function ChartShell({ title, subtitle, height = 380, option }: ChartShellProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    if (!chartRef.current) {
      chartRef.current = echarts.init(el, undefined, { renderer: "canvas" });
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
      <div className="mb-1.5 px-1">
        <div className="text-sm font-semibold leading-snug text-slate-100">{title}</div>
        {subtitle && (
          <div className="mt-0.5 text-[11px] leading-snug text-slate-400">{subtitle}</div>
        )}
      </div>
      <div ref={containerRef} style={{ height: `${height}px`, width: "100%" }} />
    </div>
  );
}
