import { useMemo } from 'react'
import Chart, { css } from './Chart'
import { useGeo } from '../lib/store'
import { Skeleton } from './ui'

export type MapVal = { v: number | null; label?: string }
type Props = {
  values: Record<number, MapVal>; mode?: 'risk' | 'continuous'; height?: number; onPick?: (code: number) => void; selected?: number | null
  unit?: string; range?: [number, number]; diverging?: boolean; amber?: number; red?: number; name?: string
}

/** District choropleth built with ECharts' map series + a state-outline layer (no tiles, works offline). */
export default function RiskMap({ values, mode = 'risk', height = 520, onPick, selected, unit = '', range, diverging, amber = 0.2, red = 0.4, name = 'map' }: Props) {
  const geo = useGeo()
  const maps = useMemo(() => {
    if (!geo) return undefined
    const d = JSON.parse(JSON.stringify(geo.districts))
    d.features.forEach((f: any) => { f.properties.label = `${f.properties.name}, ${f.properties.state}`; f.properties.name = String(f.properties.dist_code) })
    return { districts: d }
  }, [geo])
  const outlines = useMemo(() => {
    if (!geo) return []
    const out: any[] = []
    geo.states.features.forEach((f: any) => {
      const g = f.geometry
      const polys = g.type === 'Polygon' ? [g.coordinates] : g.coordinates
      polys.forEach((p: any) => p.forEach((ring: any) => out.push({ coords: ring })))
    })
    return out
  }, [geo])

  const option = useMemo(() => {
    if (!geo || !maps) return null
    const labels: Record<string, string> = {}
    maps.districts.features.forEach((f: any) => { labels[f.properties.name] = f.properties.label })
    const data = Object.entries(values).map(([k, x]) => ({ name: k, value: x.v, label: x.label, itemStyle: selected === +k ? { borderColor: css('--gold'), borderWidth: 2.5 } : undefined }))
    const nodata = css('--rule')
    const vm = mode === 'risk'
      ? { type: 'piecewise', pieces: [{ lt: amber, label: `Green  (P < ${amber})`, color: css('--green') }, { gte: amber, lt: red, label: `Amber  (${amber}–${red})`, color: css('--amber') }, { gte: red, label: `Red  (P ≥ ${red})`, color: css('--red') }],
          right: 4, bottom: 4, textStyle: { color: css('--muted'), fontSize: 11 }, itemWidth: 12, itemHeight: 12 }
      : { type: 'continuous', min: range?.[0] ?? 0, max: range?.[1] ?? 1, calculable: true, right: 4, bottom: 4, itemHeight: 90, textStyle: { color: css('--muted') },
          inRange: { color: diverging ? [css('--red'), '#f6e7c1', css('--accent')] : ['#e5f4ec', '#7cc9a2', '#0f7a55', '#0a3d2b'] } }
    return {
      tooltip: { trigger: 'item', formatter: (p: any) => { const d = values[+p.name]; return `<b>${labels[p.name] ?? p.name}</b><br/>${d?.v == null ? 'no data' : (mode === 'risk' ? `P(failure) ${(d.v * 100).toFixed(0)}%` : `${d.v.toFixed(2)}${unit}`)}${d?.label ? '<br/>' + d.label : ''}` } },
      visualMap: vm,
      series: [
        { type: 'map', map: 'districts', roam: true, selectedMode: false, nameProperty: 'name', data, layoutCenter: ['50%', '50%'], layoutSize: '100%',
          itemStyle: { areaColor: nodata, borderColor: css('--card'), borderWidth: 0.25 }, emphasis: { label: { show: false }, itemStyle: { borderColor: css('--ink'), borderWidth: 1.2 } }, zlevel: 1 },
      ],
    }
  }, [geo, maps, values, mode, selected, range, diverging, unit, amber, red])

  if (!geo || !maps || !option) return <Skeleton h={height} />
  void outlines
  return <Chart option={option} height={height} onClick={(p) => p.name && onPick?.(+p.name)} name={name} maps={maps} />
}
