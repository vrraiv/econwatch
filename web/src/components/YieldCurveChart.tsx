import { useEffect, useRef } from "react";
import * as echarts from "echarts";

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
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    if (!chartRef.current) {
      chartRef.current = echarts.init(containerRef.current, undefined, {
        renderer: "canvas",
      });
    }
    const chart = chartRef.current;

    const maxTenor = Math.max(
      10,
      ...lines.flatMap((l) => l.tenors),
    );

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

    chart.setOption(
      {
        backgroundColor: "transparent",
        animationDuration: 220,
        title: {
          text: title,
          subtext: subtitle,
          left: 12,
          top: 6,
          textStyle: { color: "#f1f5f9", fontSize: 14, fontWeight: 600 },
          subtextStyle: { color: "#94a3b8", fontSize: 11 },
        },
        tooltip: {
          trigger: "item",
          backgroundColor: "rgba(15, 23, 42, 0.96)",
          borderColor: "#334155",
          textStyle: { color: "#e2e8f0", fontSize: 12 },
          formatter: (params: unknown) => {
            const p = params as { seriesName: string; value: [number, number] };
            if (!p?.value) return "";
            return `<strong>${p.seriesName}</strong><br/>Maturity: ${formatTenor(p.value[0])}<br/>Yield: <b>${p.value[1].toFixed(3)}%</b>`;
          },
        },
        legend: {
          top: 8,
          right: 14,
          textStyle: { color: "#cbd5e1", fontSize: 11 },
        },
        grid: {
          left: 52,
          right: 24,
          top: subtitle ? 58 : 48,
          bottom: 42,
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
          nameTextStyle: { color: "#64748b", fontSize: 11 },
          splitLine: { lineStyle: { color: "#1e293b" } },
          axisLabel: {
            color: "#94a3b8",
            fontSize: 11,
            formatter: (v: number) => `${v.toFixed(1)}%`,
          },
        },
        series: seriesOption,
      },
      true,
    );

    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [title, subtitle, lines]);

  useEffect(() => {
    return () => {
      chartRef.current?.dispose();
      chartRef.current = null;
    };
  }, []);

  return <div ref={containerRef} style={{ height: `${height}px`, width: "100%" }} />;
}
