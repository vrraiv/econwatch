import { useMemo } from "react";
import type * as echarts from "echarts";
import {
  buildBaseChartLayout,
  ChartShell,
  SHARED_TOOLTIP_STYLE,
  SHARED_Y_AXIS_NAME_STYLE,
} from "./ChartShell";

export interface CurveLineSpec {
  name: string;
  tenors: number[];
  yields: number[];
  dashed?: boolean;
  color?: string;
  width?: number;
}

interface YieldCurveChartProps {
  title: string;
  subtitle?: string;
  lines: CurveLineSpec[];
  height?: number;
}

const CURVE_PALETTE = [
  "#22d3ee",
  "#818cf8",
  "#34d399",
  "#fbbf24",
  "#f472b6",
  "#fb923c",
  "#a78bfa",
  "#38bdf8",
  "#4ade80",
  "#f87171",
];

function formatTenor(t: number): string {
  if (t < 1) return `${Math.round(t * 12)}M`;
  return `${t}Y`;
}

export function YieldCurveChart({
  title,
  subtitle,
  lines,
  height = 400,
}: YieldCurveChartProps) {
  const option = useMemo<echarts.EChartsOption>(() => {
    const maxTenor = Math.max(10, ...lines.flatMap((l) => l.tenors));

    const seriesOption: echarts.SeriesOption[] = lines.map((ln, idx) => {
      const color = ln.color ?? CURVE_PALETTE[idx % CURVE_PALETTE.length];
      const dataPairs = ln.tenors.map((t, i) => [t, ln.yields[i]]);
      return {
        name: ln.name,
        type: "line",
        data: dataPairs,
        smooth: 0.2,
        symbol: "circle",
        symbolSize: ln.dashed ? 4 : 6,
        lineStyle: {
          width: ln.width ?? (ln.dashed ? 1.6 : 2.3),
          type: ln.dashed ? "dashed" : "solid",
          color,
        },
        itemStyle: { color },
      };
    });

    return {
      ...buildBaseChartLayout({ showLegend: lines.length > 0, left: 54, right: 24, bottom: 44 }),
      tooltip: {
        ...SHARED_TOOLTIP_STYLE,
        trigger: "item",
        formatter: (params: unknown) => {
          const p = params as { seriesName: string; value: [number, number] };
          if (!p?.value) return "";
          return `<strong>${p.seriesName}</strong><br/>Maturity: ${formatTenor(p.value[0])}<br/>Yield: <b>${p.value[1].toFixed(3)}%</b>`;
        },
      },
      xAxis: {
        type: "value",
        name: "Maturity (Years)",
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: "#64748b", fontSize: 11 },
        min: 0,
        max: maxTenor,
        axisLine: { lineStyle: { color: "#334155" } },
        splitLine: { lineStyle: { color: "#1e293b" } },
        axisLabel: {
          color: "#94a3b8",
          fontSize: 11,
          formatter: (v: number) => (v === 0 ? "0" : `${v}Y`),
        },
      },
      yAxis: {
        type: "value",
        scale: true,
        name: "Yield (%)",
        nameGap: 12,
        nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
        splitLine: { lineStyle: { color: "#1e293b" } },
        axisLabel: {
          color: "#94a3b8",
          fontSize: 11,
          formatter: (v: number) => `${v.toFixed(1)}%`,
        },
      },
      series: seriesOption,
    };
  }, [lines]);

  return <ChartShell title={title} subtitle={subtitle} height={height} option={option} />;
}
