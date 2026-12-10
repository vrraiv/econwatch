import { useCallback, useMemo } from "react";
import type * as echarts from "echarts";
import {
  buildBaseChartLayout,
  type ChartLegendItem,
  type ChartResponsiveCtx,
  ChartShell,
  SHARED_AXIS_LABEL_STYLE,
  SHARED_AXIS_LINE_STYLE,
  SHARED_SPLIT_LINE_STYLE,
  SHARED_TOOLTIP_STYLE,
  SHARED_Y_AXIS_NAME_STYLE,
} from "./ChartShell";

export interface FanPoint {
  period: string;
  point: number;
  q10: number | null;
  q25: number | null;
  q75: number | null;
  q90: number | null;
  isBackcast?: boolean;
}

export interface OverlayModelLine {
  modelId: string;
  label: string;
  color: string;
  points: { period: string; value: number }[];
}

interface FanChartProps {
  title: string;
  subtitle?: string;
  unitLabel: string;
  historyPeriods: string[];
  historyValues: number[];
  primaryModelLabel: string;
  primaryPoints: FanPoint[];
  overlays?: OverlayModelLine[];
  height?: number;
}

export function FanChart({
  title,
  subtitle,
  unitLabel,
  historyPeriods,
  historyValues,
  primaryModelLabel,
  primaryPoints,
  overlays = [],
  height = 360,
}: FanChartProps) {
  const legendItems = useMemo<ChartLegendItem[]>(
    () => [
      {
        name: "80% Band (q10–q90)",
        shortLabel: "80% Band",
        color: "rgba(34, 211, 238, 0.45)",
        kind: "band",
      },
      {
        name: "50% Band (q25–q75)",
        shortLabel: "50% Band",
        color: "rgba(34, 211, 238, 0.72)",
        kind: "band",
      },
      {
        name: "Actual History",
        shortLabel: "Actual",
        color: "#f1f5f9",
        kind: "line",
      },
      {
        name: primaryModelLabel,
        color: "#22d3ee",
        kind: "line",
      },
      ...overlays.map((ov) => ({
        name: ov.label,
        color: ov.color,
        kind: "dashed" as const,
      })),
    ],
    [primaryModelLabel, overlays],
  );

  const buildOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
      const periodSet = new Set<string>(historyPeriods);
      for (const pt of primaryPoints) periodSet.add(pt.period);
      for (const ov of overlays) {
        for (const p of ov.points) periodSet.add(p.period);
      }
      const allPeriods = Array.from(periodSet).sort();
      const idxByPeriod = new Map<string, number>();
      allPeriods.forEach((p, i) => idxByPeriod.set(p, i));

      const histMap = new Map<string, number>();
      historyPeriods.forEach((p, i) => histMap.set(p, historyValues[i]));
      const lastHistPeriod =
        historyPeriods.length > 0 ? historyPeriods[historyPeriods.length - 1] : null;
      const lastHistVal =
        historyValues.length > 0 ? historyValues[historyValues.length - 1] : null;
      const lastHistIdx =
        lastHistPeriod !== null ? (idxByPeriod.get(lastHistPeriod) ?? 0) : 0;
      const originNearRight =
        allPeriods.length > 0 && lastHistIdx > allPeriods.length * 0.72;

      const histLineData: (number | null)[] = allPeriods.map((p) =>
        histMap.has(p) ? (histMap.get(p) ?? null) : null,
      );

      const primMap = new Map<string, FanPoint>();
      for (const pt of primaryPoints) primMap.set(pt.period, pt);

      const primLineData: (
        | number
        | null
        | {
            value: number;
            symbol?: string;
            symbolSize?: number;
            itemStyle?: { color: string; borderColor: string; borderWidth: number };
          }
      )[] = allPeriods.map((p) => {
        const fp = primMap.get(p);
        if (fp) {
          if (fp.isBackcast) {
            return {
              value: fp.point,
              symbol: "emptyCircle",
              symbolSize: 7,
              itemStyle: { color: "#0f172a", borderColor: "#22d3ee", borderWidth: 2 },
            };
          }
          return fp.point;
        }
        if (p === lastHistPeriod && lastHistVal !== null) return lastHistVal;
        return null;
      });

      const buildBandAnchors = (
        lowKey: "q10" | "q25",
        highKey: "q90" | "q75",
      ): [number, number, number][] => {
        const pts: [number, number, number][] = [];
        if (lastHistPeriod !== null && lastHistVal !== null && idxByPeriod.has(lastHistPeriod)) {
          const hi = idxByPeriod.get(lastHistPeriod)!;
          const firstFcstIdx = primaryPoints.length
            ? Math.min(...primaryPoints.map((p) => idxByPeriod.get(p.period) ?? 999))
            : 999;
          if (firstFcstIdx > hi) {
            pts.push([hi, lastHistVal, lastHistVal]);
          }
        }
        const sortedPrimary = [...primaryPoints].sort((a, b) => a.period.localeCompare(b.period));
        for (const fp of sortedPrimary) {
          const idx = idxByPeriod.get(fp.period);
          const lo = fp[lowKey];
          const hi = fp[highKey];
          if (idx !== undefined && lo !== null && hi !== null) {
            pts.push([idx, lo, hi]);
          }
        }
        return pts;
      };

      const band80 = buildBandAnchors("q10", "q90");
      const band50 = buildBandAnchors("q25", "q75");

      const allNums: number[] = [];
      for (const v of historyValues) if (Number.isFinite(v)) allNums.push(v);
      for (const p of primaryPoints) {
        allNums.push(p.point);
        if (p.q10 !== null) allNums.push(p.q10);
        if (p.q90 !== null) allNums.push(p.q90);
      }
      for (const ov of overlays) {
        for (const p of ov.points) if (Number.isFinite(p.value)) allNums.push(p.value);
      }
      const yMinRaw = allNums.length ? Math.min(...allNums) : 0;
      const yMaxRaw = allNums.length ? Math.max(...allNums) : 5;
      const pad = Math.max((yMaxRaw - yMinRaw) * 0.12, 0.35);

      const makePolygonSeries = (
        name: string,
        anchors: [number, number, number][],
        fillColor: string,
        swatchColor: string,
        z: number,
      ): echarts.SeriesOption => ({
        name,
        type: "custom",
        silent: true,
        z,
        itemStyle: { color: swatchColor },
        renderItem: (_params, api) => {
          if (anchors.length < 2) return null;
          const upperPts = anchors.map(([idx, _lo, hi]) => api.coord([idx, hi]));
          const lowerPts = [...anchors].reverse().map(([idx, lo, _hi]) => api.coord([idx, lo]));
          return {
            type: "polygon",
            shape: { points: [...upperPts, ...lowerPts] },
            style: { fill: fillColor },
          };
        },
        data: anchors.length >= 2 ? [0] : [],
      });

      const overlaySeries: echarts.SeriesOption[] = overlays.map((ov) => {
        const m = new Map<string, number>();
        for (const p of ov.points) m.set(p.period, p.value);
        return {
          name: ov.label,
          type: "line",
          data: allPeriods.map((p) => {
            if (m.has(p)) return m.get(p)!;
            if (p === lastHistPeriod && lastHistVal !== null) return lastHistVal;
            return null;
          }),
          connectNulls: true,
          symbol: "circle",
          symbolSize: ctx.isNarrow ? 5 : 4,
          lineStyle: { width: 1.7, type: "dashed", color: ov.color },
          itemStyle: { color: ov.color },
          z: 5,
        };
      });

      const series: echarts.SeriesOption[] = [
        makePolygonSeries(
          "80% Band (q10–q90)",
          band80,
          "rgba(34, 211, 238, 0.20)",
          "rgba(34, 211, 238, 0.45)",
          1,
        ),
        makePolygonSeries(
          "50% Band (q25–q75)",
          band50,
          "rgba(34, 211, 238, 0.36)",
          "rgba(34, 211, 238, 0.72)",
          2,
        ),
        {
          name: "Actual History",
          type: "line",
          data: histLineData,
          connectNulls: true,
          symbol: "circle",
          symbolSize: ctx.isNarrow ? 5 : 4,
          lineStyle: { width: 2.4, color: "#f1f5f9" },
          itemStyle: { color: "#f1f5f9" },
          z: 6,
          markLine:
            lastHistPeriod !== null
              ? {
                  silent: true,
                  symbol: "none",
                  lineStyle: { color: "#94a3b8", type: "dashed", width: 1.2 },
                  label: {
                    show: true,
                    formatter: ctx.isNarrow ? "Fcst →" : "Forecast →",
                    color: "#cbd5e1",
                    fontSize: 11,
                    position: originNearRight ? "insideStartTop" : "insideEndTop",
                  },
                  data: [{ xAxis: lastHistPeriod }],
                }
              : undefined,
        },
        {
          name: primaryModelLabel,
          type: "line",
          data: primLineData,
          connectNulls: true,
          symbol: "circle",
          symbolSize: 6,
          lineStyle: { width: 2.8, color: "#22d3ee" },
          itemStyle: { color: "#22d3ee", borderColor: "#0f172a", borderWidth: 1.5 },
          z: 7,
        },
        ...overlaySeries,
      ];

      const digits = unitLabel === "bps" ? 0 : 2;
      const fmt = (v: number | null) =>
        v === null || !Number.isFinite(v)
          ? "—"
          : `${v.toFixed(digits)}${unitLabel === "bps" ? " bps" : unitLabel.includes("%") ? "%" : ""}`;

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 10,
          right: ctx.isNarrow ? 8 : 14,
          top: ctx.isNarrow ? 14 : 26,
          bottom: 26,
        }),
        tooltip: {
          ...SHARED_TOOLTIP_STYLE,
          trigger: "axis",
          formatter: (params: unknown) => {
            const list = Array.isArray(params) ? params : [];
            if (list.length === 0) return "";
            const period = String((list[0] as { axisValue?: string }).axisValue ?? "");
            const activeSeriesNames = new Set(
              list.map((item) => String((item as { seriesName?: string }).seriesName ?? "")),
            );
            const rowStyle =
              "display:flex;flex-wrap:wrap;justify-content:space-between;gap:2px 10px";
            const rows: string[] = [
              `<div style="font-weight:700;margin-bottom:4px;color:#fff">${period}</div>`,
            ];
            if (histMap.has(period) && activeSeriesNames.has("Actual History")) {
              rows.push(
                `<div style="${rowStyle}"><span style="color:#cbd5e1">Actual:</span><b>${fmt(histMap.get(period)!)}</b></div>`,
              );
            }
            const fp = primMap.get(period);
            if (fp && activeSeriesNames.has(primaryModelLabel)) {
              const ptLabel = fp.isBackcast ? `${primaryModelLabel} (Backcast)` : primaryModelLabel;
              rows.push(
                `<div style="${rowStyle}"><span style="color:#22d3ee">${ptLabel}:</span><b style="color:#22d3ee">${fmt(fp.point)}</b></div>`,
              );
              if (fp.q25 !== null && fp.q75 !== null) {
                rows.push(
                  `<div style="${rowStyle};font-size:11px;color:#94a3b8"><span>50% [q25–q75]:</span><span>[${fmt(fp.q25)}, ${fmt(fp.q75)}]</span></div>`,
                );
              }
              if (fp.q10 !== null && fp.q90 !== null) {
                rows.push(
                  `<div style="${rowStyle};font-size:11px;color:#94a3b8"><span>80% [q10–q90]:</span><span>[${fmt(fp.q10)}, ${fmt(fp.q90)}]</span></div>`,
                );
              }
            }
            for (const ov of overlays) {
              if (!activeSeriesNames.has(ov.label)) continue;
              const hit = ov.points.find((p) => p.period === period);
              if (hit) {
                rows.push(
                  `<div style="${rowStyle};font-size:11px"><span style="color:${ov.color}">${ov.label}:</span><span style="color:${ov.color}">${fmt(hit.value)}</span></div>`,
                );
              }
            }
            return rows.join("");
          },
        },
        xAxis: {
          type: "category",
          data: allPeriods,
          axisLine: SHARED_AXIS_LINE_STYLE,
          axisLabel: {
            ...SHARED_AXIS_LABEL_STYLE,
            hideOverlap: true,
            formatter: ctx.isNarrow
              ? (val: string) => val.replace(/^20(\d{2})-Q([1-4])$/, "'$1Q$2")
              : undefined,
          },
        },
        yAxis: {
          type: "value",
          min: Number((yMinRaw - pad).toFixed(2)),
          max: Number((yMaxRaw + pad).toFixed(2)),
          name: ctx.isNarrow ? undefined : unitLabel,
          nameGap: 10,
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
          axisLabel: {
            ...SHARED_AXIS_LABEL_STYLE,
            formatter: (v: number) =>
              unitLabel === "bps" ? `${Math.round(v)}` : `${v.toFixed(1)}%`,
          },
        },
        series,
      };
    },
    [unitLabel, historyPeriods, historyValues, primaryModelLabel, primaryPoints, overlays],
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
