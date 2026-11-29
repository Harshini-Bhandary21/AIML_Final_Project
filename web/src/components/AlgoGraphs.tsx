import { useMemo } from 'react'
import Chart, { SERIES, palette } from './Chart'
import { Insight } from './ui'

export type GraphSpec = { id: string; title: string; kind: 'bar' | 'lines' | 'hist' | 'tree' | 'curve' | 'scatter' | 'note'; note?: string; [k: string]: any }

/** Renders one algorithm graph from its JSON spec (all graph kinds produced by ml/graphs.py). */
export function GraphCard({ g }: { g: GraphSpec }) {
  const p = palette()
  const option = useMemo(() => {
    if (g.kind === 'bar') {
      const rows = g.labels.map((l: string, i: number) => ({ l, v: g.values[i] }))
      const horiz = g.horizontal
      const data = (horiz ? [...rows].reverse() : rows).map((r: any) => ({ value: r.v, itemStyle: { color: g.signed ? (r.v >= 0 ? p.red : p.green) : p.accent } }))
      const cat = { type: 'category', data: (horiz ? [...rows].reverse() : rows).map((r: any) => r.l), axisLabel: { interval: 0, rotate: horiz ? 0 : 0 } }
      return { grid: { left: horiz ? 150 : 50, right: 20, top: 16, bottom: g.xName ? 40 : 28 }, tooltip: { trigger: 'axis' },
        xAxis: horiz ? { type: 'value' } : { ...cat, name: g.xName, nameLocation: 'middle', nameGap: 26 }, yAxis: horiz ? cat : { type: 'value' }, series: [{ type: 'bar', data }] }
    }
    if (g.kind === 'lines') {
      return { grid: { left: 54, right: 16, top: 52, bottom: 42 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: g.x, name: g.xName, nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', scale: true, name: g.yName }, series: g.series.map((s: any, i: number) => ({ name: s.name, type: 'line', data: s.y, smooth: true, symbolSize: 6, lineStyle: { width: 3 }, itemStyle: { color: SERIES[i % 7] } })) }
    }
    if (g.kind === 'hist') {
      const mid = g.edges.slice(0, -1).map((e: number, i: number) => ((e + g.edges[i + 1]) / 2).toFixed(2))
      const cols = [p.green, p.red, SERIES[2]]
      return { grid: { left: 54, right: 16, top: 44, bottom: 42 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: mid, name: g.xName, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'count', ...(g.series.length > 1 ? { type: 'log', min: 1 } : {}) },
        series: g.series.map((s: any, i: number) => ({ name: s.name, type: 'bar', data: s.counts.map((c: number) => (g.series.length > 1 ? Math.max(c, 0.8) : c)), itemStyle: { color: g.series.length > 1 ? cols[i] : p.accent, opacity: 0.8 }, barGap: '-100%', barCategoryGap: '10%' })) }
    }
    if (g.kind === 'curve') {
      return { grid: { left: 54, right: 16, top: 52, bottom: 42 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'value', name: g.xName, min: 0, max: 1, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: g.yName, min: 0, max: 1 },
        series: [...g.series.map((s: any, i: number) => ({ name: s.name, type: 'line', data: s.x.map((x: number, k: number) => [x, s.y[k]]), showSymbol: false, lineStyle: { width: 3 }, itemStyle: { color: SERIES[i % 7] } })),
          ...(g.diag ? [{ name: 'random', type: 'line', data: [[0, 0], [1, 1]], showSymbol: false, lineStyle: { type: 'dashed', color: p.muted } }] : [])] }
    }
    if (g.kind === 'scatter') {
      const lo = Math.min(...g.x, ...g.y), hi = Math.max(...g.x, ...g.y)
      return { grid: { left: 56, right: 16, top: 20, bottom: 44 }, tooltip: {}, xAxis: { type: 'value', name: g.xName, scale: true, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: g.yName, scale: true },
        series: [{ type: 'scatter', symbolSize: 5, data: g.x.map((x: number, i: number) => [x, g.y[i]]), itemStyle: { color: p.accent, opacity: 0.4 } }, ...(g.diag ? [{ type: 'line', data: [[lo, lo], [hi, hi]], showSymbol: false, lineStyle: { type: 'dashed', color: p.gold, width: 2 } }] : [])] }
    }
    if (g.kind === 'tree') {
      const color = (n: any) => (n.value > 0.4 ? p.red : n.value > 0.2 ? p.amber : p.green)
      const paint = (n: any): any => ({ ...n, itemStyle: { color: color(n), borderColor: color(n) }, children: n.children?.map(paint) })
      return { tooltip: { formatter: (q: any) => `${q.name.replace(/\n/g, '<br/>')}` }, series: [{ type: 'tree', data: [paint(g.root)], orient: 'LR', top: '4%', left: '4%', bottom: '4%', right: '22%', symbolSize: 12, expandAndCollapse: false, initialTreeDepth: -1,
        label: { position: 'top', verticalAlign: 'bottom', fontSize: 10.5, color: p.ink, distance: 4 }, leaves: { label: { position: 'right', verticalAlign: 'middle', align: 'left' } }, lineStyle: { color: p.rule, width: 1.5 } }] }
    }
    return null
  }, [g])
  return (
    <div className="rounded-card border border-rule bg-card p-4 shadow-card">
      <h3 className="text-[15.5px] font-bold">{g.title}</h3>
      {g.kind === 'note' ? null : <Chart option={option} height={g.kind === 'tree' ? 360 : 280} name={g.id} />}
      {g.note && <Insight items={[g.note]} className="!mt-2 !text-[13px]" />}
    </div>
  )
}

export function GraphGrid({ graphs }: { graphs: GraphSpec[] }) {
  return <div className="grid gap-4 lg:grid-cols-2">{graphs.map(g => <div key={g.id} className={g.kind === 'tree' ? 'lg:col-span-2' : ''}><GraphCard g={g} /></div>)}</div>
}
