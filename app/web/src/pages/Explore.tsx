import { useMemo, useState } from 'react'
import { Play, Pause } from 'lucide-react'
import { useEffect } from 'react'
import { Card, PageHeader, Seg, Select, Skeleton, Insight, Field, Slider, Btn } from '../components/ui'
import Chart, { SERIES, palette } from '../components/Chart'
import RiskMap from '../components/RiskMap'
import { useApi } from '../lib/hooks'
import { useColumns, useDistricts } from '../lib/store'

const TABS = [['hist', 'Histogram & KDE'], ['box', 'Box plot'], ['scatter', 'Scatter + trend'], ['corr', 'Correlation'], ['series', 'District time series'], ['map', 'Map by year'], ['failure_by_year', 'Failure by year'], ['bi', 'BI tool']] as const
const LOOKER = (import.meta as any).env?.VITE_LOOKER_URL as string | undefined

export default function Explore() {
  const [tab, setTab] = useState<string>('hist')
  const cols = useColumns()
  const opts = useMemo(() => (cols?.numeric ?? []).map((c: any) => ({ v: c.name, l: c.name })), [cols])
  const [x, setX] = useState('mid_rain'); const [y, setY] = useState('anomaly_pct'); const [by, setBy] = useState('failure'); const [boxBy, setBoxBy] = useState('state')
  const [method, setMethod] = useState<'pearson' | 'spearman'>('pearson'); const [bins, setBins] = useState(30)
  const [year, setYear] = useState(2002); const [mapVar, setMapVar] = useState('anomaly_pct'); const [play, setPlay] = useState(false)
  const [dist, setDist] = useState(1); const districts = useDistricts()
  const corrVars = ['mid_rain', 'mid_dry_spell', 'mid_heat_days', 'mid_tmax', 'cum_mid_spei', 'irrig_lag', 'hist_fail', 'lag_anom', 'yield_kgha', 'anomaly_pct']

  useEffect(() => { if (!play) return; const h = setInterval(() => setYear(v => (v >= 2026 ? 1990 : v + 1)), 900); return () => clearInterval(h) }, [play])

  const body = tab === 'hist' ? { x, by, bins } : tab === 'box' ? { x, by: boxBy } : tab === 'scatter' ? { x, y } : tab === 'corr' ? { variables: corrVars, method } : tab === 'series' ? { district: dist, variables: ['yield_kgha', 'mid_rain', 'cum_mid_spei'] } : tab === 'map' ? { x: mapVar, year, labelled_only: false } : {}
  const res = useApi<any>(tab === 'bi' ? null : `/api/explore/${tab}`, body, [tab, JSON.stringify(body)], 200)
  const d = res.data
  const p = palette()

  const option = useMemo(() => {
    if (!d) return null
    if (tab === 'hist') {
      const mid = d.edges.slice(0, -1).map((e: number, i: number) => ((e + d.edges[i + 1]) / 2).toFixed(1))
      const keys = Object.keys(d.series).filter(k => k !== 'all' || by !== 'failure')
      return { grid: { left: 52, right: 20, top: 40, bottom: 44 }, legend: { top: 4 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: mid, name: x, nameLocation: 'middle', nameGap: 28 }, yAxis: { type: 'value', name: 'count' },
        series: [...keys.map((k, i) => ({ name: k, type: 'bar', stack: by === 'failure' ? 'a' : undefined, data: d.series[k], itemStyle: { color: k === 'failure' ? p.red : k === 'normal' ? p.accent : SERIES[i] }, barCategoryGap: '8%' })),
          { name: 'KDE (scaled)', type: 'line', xAxisIndex: 0, smooth: true, showSymbol: false, data: d.kde.x.map((_: number, i: number) => [Math.min(mid.length - 1, Math.max(0, Math.round((d.kde.x[i] - d.edges[0]) / (d.edges[1] - d.edges[0]) - 0.5))), d.kde.y[i] * Math.max(...Object.values<any>(d.series).map((s: any) => Math.max(...s))) / Math.max(...d.kde.y)]), lineStyle: { color: p.gold, width: 2 }, z: 5 }] }
    }
    if (tab === 'box') return { grid: { left: 70, right: 20, top: 24, bottom: 70 }, tooltip: { trigger: 'item' }, xAxis: { type: 'category', data: d.boxes.map((b: any) => b.name), axisLabel: { rotate: 35, interval: 0 } }, yAxis: { type: 'value', name: x, scale: true },
      series: [{ type: 'boxplot', data: d.boxes.map((b: any) => b.stats), itemStyle: { color: p.accent + '33', borderColor: p.accent } }, { type: 'scatter', symbolSize: 4, itemStyle: { color: p.gold }, data: d.boxes.flatMap((b: any, i: number) => b.outliers.map((o: number) => [i, o])) }] }
    if (tab === 'scatter') {
      const pts = d.points.x.map((v: number, i: number) => [v, d.points.y[i], d.points.failure[i]])
      return { grid: { left: 60, right: 20, top: 30, bottom: 48 }, tooltip: { trigger: 'item' }, xAxis: { type: 'value', name: x, scale: true, nameLocation: 'middle', nameGap: 28 }, yAxis: { type: 'value', name: y, scale: true },
        series: [{ type: 'scatter', symbolSize: 5, data: pts.filter((q: any) => !q[2]), itemStyle: { color: p.accent, opacity: 0.35 }, name: 'normal' }, { type: 'scatter', symbolSize: 6, data: pts.filter((q: any) => q[2]), itemStyle: { color: p.red, opacity: 0.55 }, name: 'failure' },
          { type: 'line', data: d.line.x.map((v: number, i: number) => [v, d.line.y[i]]), showSymbol: false, lineStyle: { color: p.gold, width: 3 }, name: 'OLS trend' }], legend: { top: 0 } }
    }
    if (tab === 'corr') return { grid: { left: 110, right: 20, top: 10, bottom: 90 }, tooltip: { formatter: (q: any) => `${d.labels[q.value[0]]} × ${d.labels[q.value[1]]}: <b>${q.value[2]}</b>` },
      xAxis: { type: 'category', data: d.labels, axisLabel: { rotate: 40, interval: 0 }, splitArea: { show: true } }, yAxis: { type: 'category', data: d.labels },
      visualMap: { min: -1, max: 1, calculable: true, orient: 'horizontal', left: 'center', bottom: 0, inRange: { color: [p.red, '#f7f3e8', p.accent] }, textStyle: { color: p.muted } },
      series: [{ type: 'heatmap', data: d.matrix.flatMap((r: number[], i: number) => r.map((v, j) => [j, i, +v.toFixed(2)])), label: { show: true, fontSize: 10, color: '#111' } }] }
    if (tab === 'series') {
      const ks = Object.keys(d.series)
      return { grid: { left: 60, right: 60, top: 40, bottom: 40 }, tooltip: { trigger: 'axis' }, legend: { top: 4 }, xAxis: { type: 'category', data: d.years },
        yAxis: ks.slice(0, 2).map((k, i) => ({ type: 'value', name: k, scale: true, position: i ? 'right' : 'left', splitLine: { show: !i } })),
        series: ks.map((k, i) => ({ name: k, type: 'line', yAxisIndex: Math.min(i, 1), data: d.series[k], smooth: true, showSymbol: false, lineStyle: { width: 2.5 },
          markArea: i === 0 ? { itemStyle: { color: p.red + '33' }, data: d.failure_years.map((fy: number) => [{ xAxis: String(fy) }, { xAxis: String(fy) }]) } : undefined })) }
    }
    if (tab === 'failure_by_year') return { grid: { left: 54, right: 20, top: 30, bottom: 40 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: d.years }, yAxis: { type: 'value', name: 'failure rate', axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}%` } },
      series: [{ type: 'bar', data: d.rate, itemStyle: { color: (q: any) => (q.value > 0.25 ? p.red : p.accent) } }] }
    return null
  }, [d, tab, x, y, by, p.accent])

  const mapVals = d && tab === 'map' ? Object.fromEntries(Object.entries(d.values).map(([k, v]: any) => [k, { v }])) : {}
  return (
    <div className="space-y-6">
      <PageHeader step="C · Exploration & visualisation" title="Explore" lead="Seven charts, each with a short reading from the live data."
        why="Charts show what tables hide: group gaps, which weather separates failure from normal, and when failures cluster. The BI tab shows the same data in a BI tool." />
      <div className="flex flex-wrap gap-2">{TABS.map(([k, l]) => <button key={k} onClick={() => setTab(k)} className={`rounded-xl border px-3.5 py-1.5 text-[13.5px] font-semibold transition ${tab === k ? 'border-accent bg-accent text-white dark:text-[#06140e]' : 'border-rule bg-card hover:bg-tint'}`}>{l}</button>)}</div>
      <Card>
        <div className="mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {(tab === 'hist' || tab === 'box' || tab === 'scatter') && <Field label={tab === 'scatter' ? 'X variable' : 'Variable'}><Select value={x} onChange={setX} options={opts} /></Field>}
          {tab === 'scatter' && <Field label="Y variable"><Select value={y} onChange={setY} options={opts} /></Field>}
          {tab === 'hist' && <><Field label="Split by"><Seg value={by} onChange={setBy} options={[{ v: 'none', l: 'none' }, { v: 'failure', l: 'failure' }]} /></Field><Slider label="Bins" value={bins} onChange={setBins} min={10} max={60} /></>}
          {tab === 'box' && <Field label="Group"><Seg value={boxBy} onChange={setBoxBy} options={['state', 'zone', 'decade', 'irrigation'].map(v => ({ v, l: v }))} /></Field>}
          {tab === 'corr' && <Field label="Method"><Seg value={method} onChange={setMethod} options={[{ v: 'pearson', l: 'Pearson' }, { v: 'spearman', l: 'Spearman' }]} /></Field>}
          {tab === 'series' && <Field label="District"><Select value={String(dist)} onChange={v => setDist(+v)} options={(districts?.items ?? []).map((i: any) => ({ v: String(i.dist_code), l: `${i.district}, ${i.state}` }))} /></Field>}
          {tab === 'map' && <><Field label="Variable"><Select value={mapVar} onChange={setMapVar} options={opts} /></Field><div className="sm:col-span-2 flex items-end gap-3"><Btn kind="ghost" small onClick={() => setPlay(!play)}>{play ? <Pause size={14} /> : <Play size={14} />} {play ? 'Pause' : 'Play'}</Btn><div className="flex-1"><Slider label="Year" value={year} onChange={setYear} min={1990} max={2026} /></div></div></>}
        </div>
        {tab === 'bi' ? <BI /> : res.error ? <div className="text-risk-red">{res.error}</div> : !d ? <Skeleton h={360} /> : tab === 'map' ? <RiskMap values={mapVals} mode="continuous" range={[d.min, d.max]} diverging={mapVar === 'anomaly_pct' || mapVar.includes('spei')} unit="" height={480} name={`map-${mapVar}-${year}`} /> :
          tab === 'failure_by_year' ? <><Chart option={option} height={340} name="failure-by-year" /><div className="mt-4 grid gap-2 sm:grid-cols-5">{d.states.slice(0, 10).map((s: any) => <div key={s.state} className="rounded-xl border border-rule p-2 text-[13px]"><b>{s.state}</b><div className="num text-risk-red">{(s.rate * 100).toFixed(0)}% failed</div></div>)}</div></> :
          <Chart option={option} height={tab === 'corr' ? 480 : 360} name={`explore-${tab}`} />}
        {d && tab !== 'bi' && <Insight items={d.inference} />}
      </Card>
    </div>
  )
}

function BI() {
  return (
    <div className="space-y-4">
      <p className="text-[14.5px]">The BI tool part: export the data as one CSV (one row per district-season) and build a <b>Looker Studio</b> dashboard from it.</p>
      {LOOKER ? <iframe title="Looker Studio report" src={LOOKER} className="h-[620px] w-full rounded-xl border border-rule" allowFullScreen /> :
        <div className="rounded-xl border border-dashed border-rule p-6 text-[14px] text-muted">
          <p className="font-semibold text-ink">No Looker Studio report linked yet.</p>
          <ol className="mt-2 list-decimal space-y-1 pl-5"><li>Download the CSV below.</li><li>Looker Studio → Create → Data source → File upload.</li><li>Add: state map of failure rate, failure rate by year, rain vs anomaly scatter, state filter.</li><li>Embed: copy the report URL into <code>VITE_LOOKER_URL</code> and rebuild.</li></ol></div>}
      <a href="/api/data/bi_export"><Btn>Download BI export (CSV)</Btn></a>
    </div>
  )
}
