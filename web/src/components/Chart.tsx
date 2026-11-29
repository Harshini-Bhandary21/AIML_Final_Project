import { useEffect, useRef } from 'react'
import * as echarts from 'echarts/core'
import { BarChart, LineChart, ScatterChart, BoxplotChart, HeatmapChart, MapChart, CustomChart, TreeChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, LegendComponent, VisualMapComponent, TitleComponent, DataZoomComponent, MarkLineComponent, MarkAreaComponent, ToolboxComponent, GeoComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([BarChart, LineChart, ScatterChart, BoxplotChart, HeatmapChart, MapChart, CustomChart, TreeChart, GridComponent, TooltipComponent, LegendComponent, VisualMapComponent,
  TitleComponent, DataZoomComponent, MarkLineComponent, MarkAreaComponent, ToolboxComponent, GeoComponent, CanvasRenderer])

export const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim()
/** Palette read from the live CSS tokens so charts follow light / dark mode. */
export const palette = () => ({ ink: css('--ink'), muted: css('--muted'), rule: css('--rule'), grid: css('--chart-grid'), accent: css('--accent'), gold: css('--gold'),
  red: css('--red'), amber: css('--amber'), green: css('--green'), bg: css('--card') })
export const SERIES = ['#0f7a55', '#e2a72e', '#3a7ca5', '#8e6bbf', '#c4623b', '#5aa9a0', '#9a9a2e']

type Props = { option: any; height?: number; className?: string; onClick?: (p: any) => void; name?: string; maps?: Record<string, any> }

export default function Chart({ option, height = 320, className = '', onClick, name = 'chart', maps }: Props) {
  const el = useRef<HTMLDivElement>(null)
  const inst = useRef<echarts.ECharts | null>(null)
  const last = useRef<any>(null)

  const build = () => {
    const p = palette()
    const base = {
      textStyle: { fontFamily: 'Inter, system-ui, sans-serif', color: p.muted }, color: SERIES, animationDuration: 350,
      tooltip: { backgroundColor: p.bg, borderColor: p.rule, textStyle: { color: p.ink, fontSize: 12.5 }, confine: true },
      toolbox: { right: 4, top: 0, itemSize: 13, iconStyle: { borderColor: p.muted }, feature: { saveAsImage: { title: 'Save PNG', pixelRatio: 2, name, backgroundColor: p.bg } } },
    }
    return { ...base, ...option }
  }
  const axisTheme = (o: any) => {
    const p = palette()
    const fix = (a: any) => (a ? (Array.isArray(a) ? a : [a]).map((x: any) => ({ axisLine: { lineStyle: { color: p.rule } }, axisLabel: { color: x.type === 'category' ? p.ink : p.muted }, nameTextStyle: { color: p.muted }, splitLine: { lineStyle: { color: p.grid } }, ...x })) : a)
    const grid = o.grid && o.legend && !Array.isArray(o.grid) ? { ...o.grid, top: Math.max(o.grid.top ?? 0, 52) } : o.grid   // keep legends clear of axis titles
    return { ...o, grid, xAxis: fix(o.xAxis), yAxis: fix(o.yAxis), legend: o.legend ? { textStyle: { color: p.muted }, left: 'center', ...o.legend } : o.legend }
  }

  useEffect(() => {
    if (!el.current) return
    inst.current = echarts.init(el.current, undefined, { renderer: 'canvas' })
    if (maps) Object.entries(maps).forEach(([k, v]) => echarts.registerMap(k, v))
    const ro = new ResizeObserver(() => inst.current?.resize())
    ro.observe(el.current)
    const mo = new MutationObserver(() => { if (last.current && inst.current) inst.current.setOption(axisTheme(build()), true) })
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => { ro.disconnect(); mo.disconnect(); inst.current?.dispose() }
    // eslint-disable-next-line
  }, [])
  useEffect(() => {
    if (!inst.current) return
    if (maps) Object.entries(maps).forEach(([k, v]) => echarts.registerMap(k, v))
    last.current = option
    inst.current.setOption(axisTheme(build()), true)
    inst.current.off('click')
    if (onClick) inst.current.on('click', onClick)
    // eslint-disable-next-line
  }, [option, maps])
  return <div ref={el} className={className} style={{ height, width: '100%' }} role="img" aria-label={name} />
}
