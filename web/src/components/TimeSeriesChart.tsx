import { useCallback, useMemo } from "react";
import * as echarts from "echarts";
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

export interface PlotLine {
  name: string;
  dates: string[];
  values: (number | null)[];
  color?: string;
  dashed?: boolean;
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
  const legendItems = useMemo<ChartLegendItem[]>(() => {
    if (lines.length <= 1) return [];
    return lines.map((ln, idx) => ({
      name: ln.name,
      shortLabel: ln.name.includes(" (") ? ln.name.split(" (")[0] : ln.name,
      color: ln.color ?? PALETTE[idx % PALETTE.length],
      kind: ln.dashed ? "dashed" : "line",
    }));
  }, [lines]);

  const buildOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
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
          lineStyle: {
            width: lines.length === 1 ? 2.4 : 2.0,
            type: ln.dashed ? "dashed" : "solid",
            color,
          },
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

      const sliderZoom: echarts.DataZoomComponentOption = {
        type: "slider",
        height: ctx.isNarrow ? 22 : 20,
        bottom: ctx.isNarrow ? 6 : 10,
        left: ctx.isNarrow ? 20 : 36,
        right: ctx.isNarrow ? 20 : 36,
        showDetail: !ctx.isNarrow,
        borderColor: "#475569",
        backgroundColor: "#0f172a",
        fillerColor: "rgba(34, 211, 238, 0.18)",
        textStyle: { color: "#cbd5e1", fontSize: 11 },
      };

      const dataZoom: echarts.DataZoomComponentOption[] = ctx.isNarrow
        ? [sliderZoom]
        : [
            {
              type: "inside",
              start: 0,
              end: 100,
              zoomOnMouseWheel: "shift",
              moveOnMouseWheel: false,
              preventDefaultMouseMove: false,
            },
            sliderZoom,
          ];

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 10,
          right: ctx.isNarrow ? 8 : 14,
          top: ctx.isNarrow ? 12 : 24,
          bottom: ctx.isNarrow ? 42 : 50,
        }),
        tooltip: {
          ...SHARED_TOOLTIP_STYLE,
          trigger: "axis",
          formatter: (params: unknown) => {
            const list = Array.isArray(params) ? params : [];
            if (list.length === 0) return "";
            const dt = String((list[0] as { axisValue?: string }).axisValue ?? "");
            const valid = list
              .map(
                (p) =>
                  p as {
                    seriesName?: string;
                    color?: string;
                    value?: number | null;
                  },
              )
              .filter((p) => typeof p.value === "number" && Number.isFinite(p.value));
            const sorted = lines.length > 3 ? [...valid].sort((a, b) => (b.value ?? 0) - (a.value ?? 0)) : valid;
            const shown = sorted.slice(0, 10);
            const rows = [
              `<div style="font-weight:700;margin-bottom:4px;color:#fff">${dt}</div>`,
              ...shown.map((p) => {
                const rawName = p.seriesName ?? "";
                const shortName =
                  ctx.isNarrow && rawName.includes(" (") ? rawName.split(" (")[0] : rawName;
                const valDigits = unitLabel === "bps" ? 1 : 2;
                return `<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:2px 10px;font-size:11px"><span style="color:${p.color ?? "#e2e8f0"}">${shortName}</span><b>${(p.value as number).toFixed(valDigits)} ${unitLabel}</b></div>`;
              }),
            ];
            if (sorted.length > shown.length) {
              rows.push(
                `<div style="font-size:11px;color:#94a3b8;margin-top:2px">+${sorted.length - shown.length} more series</div>`,
              );
            }
            return rows.join("");
          },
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
          name: ctx.isNarrow ? undefined : unitLabel,
          nameGap: 10,
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
        },
        dataZoom,
        series: seriesOption,
      };
    },
    [unitLabel, lines, showZeroLine],
  );

  return (
    <ChartShell
      title={title}
      subtitle={subtitle}
      height={height}
      legendItems={legendItems}
      hideLegend={lines.length <= 1}
      option={buildOption}
    />
  );
}
