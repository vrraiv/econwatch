import { useMemo } from "react";
import * as echarts from "echarts";
import {
  buildBaseChartLayout,
  CHART_PALETTE,
  ChartShell,
  SHARED_AXIS_LABEL_STYLE,
  SHARED_AXIS_LINE_STYLE,
  SHARED_SPLIT_LINE_STYLE,
  SHARED_TOOLTIP_STYLE,
  SHARED_Y_AXIS_NAME_STYLE,
} from "./ChartShell";

export interface PlotLine {
  name: string;
  dates: string[];
  values: (number | null)[];
  color?: string;
}

interface TimeSeriesChartProps {
  title: string;
  subtitle?: string;
  unitLabel: string;
  lines: PlotLine[];
  height?: number;
  showZeroLine?: boolean;
}

const PALETTE = CHART_PALETTE;

export function TimeSeriesChart({
  title,
  subtitle,
  unitLabel,
  lines,
  height = 380,
  showZeroLine = true,
}: TimeSeriesChartProps) {
  const option = useMemo<echarts.EChartsOption>(() => {
    const dateSet = new Set<string>();
    for (const ln of lines) {
      for (const idx of ln.dates.keys()) {
        if (ln.values[idx] !== null && ln.values[idx] !== undefined) {
          dateSet.add(ln.dates[idx]);
        }
      }
    }
    const allDates = Array.from(dateSet).sort();

    const seriesOption: echarts.SeriesOption[] = lines.map((ln, idx) => {
      const lookup = new Map<string, number | null>();
      ln.dates.forEach((d, i) => lookup.set(d, ln.values[i]));
      const aligned = allDates.map((d) => lookup.get(d) ?? null);
      const color = ln.color ?? PALETTE[idx % PALETTE.length];

      return {
        name: ln.name,
        type: "line",
        data: aligned,
        showSymbol: false,
        connectNulls: true,
        smooth: false,
        emphasis: { focus: "series" },
        lineStyle: { width: lines.length === 1 ? 2.4 : 2.0, color },
        itemStyle: { color },
        areaStyle:
          lines.length === 1
            ? {
                color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: "rgba(34, 211, 238, 0.24)" },
                  { offset: 1, color: "rgba(34, 211, 238, 0.0)" },
                ]),
              }
            : undefined,
        markLine:
          idx === 0 && showZeroLine
            ? {
                silent: true,
                symbol: "none",
                lineStyle: { color: "#94a3b8", type: "dashed", width: 1.1 },
                data: [{ yAxis: 0 }],
                label: { show: false },
              }
            : undefined,
      };
    });

    return {
      ...buildBaseChartLayout({
        showLegend: lines.length > 1,
        left: 12,
        right: 16,
        bottom: 54,
      }),
      tooltip: {
        ...SHARED_TOOLTIP_STYLE,
        trigger: "axis",
        valueFormatter: (v: unknown) =>
          typeof v === "number" ? `${v.toFixed(2)} ${unitLabel}` : "—",
      },
      xAxis: {
        type: "category",
        data: allDates,
        axisLine: SHARED_AXIS_LINE_STYLE,
        axisLabel: { ...SHARED_AXIS_LABEL_STYLE, hideOverlap: true },
      },
      yAxis: {
        type: "value",
        scale: true,
        name: unitLabel,
        nameGap: 12,
        nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
        splitLine: SHARED_SPLIT_LINE_STYLE,
        axisLabel: SHARED_AXIS_LABEL_STYLE,
      },
      dataZoom: [
        {
          type: "inside",
          start: 0,
          end: 100,
          zoomOnMouseWheel: "shift",
          moveOnMouseWheel: false,
          preventDefaultMouseMove: false,
        },
        {
          type: "slider",
          height: 20,
          bottom: 10,
          borderColor: "#475569",
          backgroundColor: "#0f172a",
          fillerColor: "rgba(34, 211, 238, 0.18)",
          textStyle: { color: "#cbd5e1", fontSize: 11 },
        },
      ],
      series: seriesOption,
    };
  }, [unitLabel, lines, showZeroLine]);

  return <ChartShell title={title} subtitle={subtitle} height={height} option={option} />;
}
