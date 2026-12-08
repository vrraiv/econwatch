import { useCallback, useMemo } from "react";
import type * as echarts from "echarts";
import {
  buildBaseChartLayout,
  CHART_PALETTE,
  type ChartLegendItem,
  type ChartResponsiveCtx,
  ChartShell,
  SHARED_AXIS_LABEL_STYLE,
  SHARED_AXIS_LINE_STYLE,
  SHARED_SPLIT_LINE_STYLE,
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

const CURVE_PALETTE = CHART_PALETTE;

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
  const legendItems = useMemo<ChartLegendItem[]>(
    () =>
      lines.map((ln, idx) => ({
        name: ln.name,
        shortLabel: ln.name.includes(" (") && !ln.name.startsWith("Inst.")
          ? ln.name.split(" (")[0]
          : ln.name,
        color: ln.color ?? CURVE_PALETTE[idx % CURVE_PALETTE.length],
        kind: ln.dashed ? "dashed" : "line",
      })),
    [lines],
  );

  const buildOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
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
          symbolSize: ctx.isNarrow ? (ln.dashed ? 6 : 7) : ln.dashed ? 4 : 6,
          emphasis: { focus: "series", scale: 1.5 },
          lineStyle: {
            width: ln.width ?? (ln.dashed ? 1.8 : 2.4),
            type: ln.dashed ? "dashed" : "solid",
            color,
          },
          itemStyle: { color },
        };
      });

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 10,
          right: ctx.isNarrow ? 8 : 14,
          top: ctx.isNarrow ? 12 : 24,
          bottom: ctx.isNarrow ? 34 : 42,
        }),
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
          name: ctx.isNarrow ? "Years" : "Maturity (Years)",
          nameLocation: "middle",
          nameGap: ctx.isNarrow ? 22 : 26,
          nameTextStyle: { color: "#94a3b8", fontSize: 11 },
          min: 0,
          max: maxTenor,
          splitNumber: ctx.isNarrow ? 4 : 6,
          axisLine: SHARED_AXIS_LINE_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
          axisLabel: {
            ...SHARED_AXIS_LABEL_STYLE,
            hideOverlap: true,
            formatter: (v: number) => (v === 0 ? "0" : `${v}Y`),
          },
        },
        yAxis: {
          type: "value",
          scale: true,
          name: ctx.isNarrow ? undefined : "Yield (%)",
          nameGap: 10,
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
          axisLabel: {
            ...SHARED_AXIS_LABEL_STYLE,
            formatter: (v: number) => `${v.toFixed(1)}%`,
          },
        },
        series: seriesOption,
      };
    },
    [lines],
  );

  return (
    <ChartShell
      title={title}
      subtitle={subtitle}
      height={height}
      legendItems={legendItems}
      option={buildOption}
    />
  );
}
