import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, Wheat } from 'lucide-react'
import { Card, Btn, Skeleton, Badge, Insight, cx } from '../components/ui'
import Chart, { palette } from '../components/Chart'
import RiskMap from '../components/RiskMap'
import { useApi } from '../lib/hooks'
import { useDistricts, useMeta } from '../lib/store'
import { pct } from '../lib/api'

type Row = { code: number; state: string; district: string; p: number; risk: 'Red' | 'Amber' | 'Green' }

/** Front screen = the 2026 forecast: crop, risk map, and which states are most likely to fail. */
export default function Home() {
  const meta = useMeta()
  const map = useApi<any>('/api/map/risk?year=2026', undefined, [])
  const ds = useDistricts()
  const [state, setState] = useState<string | null>(null)
  const p = palette()

  const rows: Row[] = useMemo(() => {
    if (!map.data || !ds) return []
    const info: Record<number, any> = Object.fromEntries(ds.items.map((i: any) => [i.dist_code, i]))
    return map.data.items.filter((i: any) => i.p != null && info[i.dist_code])
      .map((i: any) => ({ code: i.dist_code, state: info[i.dist_code].state, district: info[i.dist_code].district, p: i.p, risk: i.risk }))
  }, [map.data, ds])

  const states = useMemo(() => {
    const g: Record<string, { n: number; red: number; amber: number; sum: number }> = {}
    rows.forEach(r => { const s = (g[r.state] ??= { n: 0, red: 0, amber: 0, sum: 0 }); s.n++; s.sum += r.p; if (r.risk === 'Red') s.red++; if (r.risk === 'Amber') s.amber++ })
    return Object.entries(g).map(([name, v]) => ({ name, ...v, mean: v.sum / v.n, atRisk: (v.red + v.amber) / v.n })).sort((a, b) => b.mean - a.mean)
  }, [rows])

  const counts = map.data?.counts
  const values = Object.fromEntries(rows.filter(r => !state || r.state === state).map(r => [r.code, { v: r.p }]))
  const top = [...rows].filter(r => !state || r.state === state).sort((a, b) => b.p - a.p).slice(0, 8)
  const worst = states[0]

  const bars = useMemo(() => states.length ? {
    grid: { left: 112, right: 16, top: 30, bottom: 24 }, legend: { top: 0, data: ['Red', 'Amber', 'Green'] }, tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    xAxis: { type: 'value', max: 100, axisLabel: { formatter: '{value}%' } }, yAxis: { type: 'category', inverse: true, data: states.slice(0, 12).map(s => s.name), axisLabel: { interval: 0 } },
    series: [['Red', p.red, 'red'], ['Amber', p.amber, 'amber'], ['Green', p.green, 'green']].map(([n, c, k]) => ({
      name: n, type: 'bar', stack: 's', itemStyle: { color: c },
      data: states.slice(0, 12).map(s => +((k === 'green' ? s.n - s.red - s.amber : (s as any)[k as string]) / s.n * 100).toFixed(1)) })),
  } : null, [states])

  return (
    <div className="space-y-6">
      <section className="rounded-[22px] border border-rule bg-tint p-6 sm:p-8">
        <div className="flex flex-wrap items-center gap-2 text-[13px] font-bold">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-gold px-3 py-1 text-[#241904]"><Wheat size={14} /> Crop: Rice (kharif)</span>
          <span className="rounded-full bg-accent-s px-3 py-1 text-accent-d">Season 2026 · forecast</span>
          <span className="rounded-full bg-accent-s px-3 py-1 text-accent-d">{meta?.districts ?? 480} districts · {meta?.states ?? 20} states</span>
        </div>
        <h1 className="display mt-3 max-w-3xl text-3xl font-extrabold sm:text-5xl">Where will rice fail in 2026?</h1>
        <p className="mt-3 max-w-2xl text-[16.5px] text-muted">
          {worst ? <><b className="text-ink">{worst.name}</b> is the highest-risk state: {worst.red} of {worst.n} districts are Red. </> : null}
          Risk = chance that yield falls below 80% of normal.
        </p>
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <Link to="/predict"><Btn>Check my field <ArrowRight size={16} /></Btn></Link>
          {counts && <div className="flex gap-2 text-[14px] font-bold"><span className="rounded-full bg-risk-red px-3 py-1 text-white">{counts.Red} Red</span><span className="rounded-full bg-risk-amber px-3 py-1 text-[#241904]">{counts.Amber} Amber</span><span className="rounded-full bg-risk-green px-3 py-1 text-white">{counts.Green} Green</span></div>}
        </div>
      </section>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <Card title={state ? `Risk map · ${state}` : 'Risk map · all states'} sub="Click a district to open it. Scroll to zoom."
          right={state ? <Btn kind="ghost" small onClick={() => setState(null)}>Show all</Btn> : undefined}>
          {map.loading && !map.data ? <Skeleton h={520} /> : <RiskMap values={values} onPick={code => { window.location.href = `/predict?d=${code}` }} height={520} name="risk-map-2026" />}
        </Card>
        <div className="space-y-5">
          <Card title="States most at risk" sub="Share of districts by risk level. Click a bar to focus the map.">
            {!bars ? <Skeleton h={340} /> : <Chart option={bars} height={360} name="state-risk" onClick={(e: any) => e.name && setState(e.name === state ? null : e.name)} />}
          </Card>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Highest-risk districts" sub={state ?? 'All states'}>
          <ul className="divide-y divide-rule">
            {top.map((r, i) => (
              <li key={r.code}><Link to={`/predict?d=${r.code}`} className="flex items-center gap-3 py-2 text-[14.5px] hover:text-accent">
                <span className="w-5 text-muted num">{i + 1}</span><span className="flex-1 font-semibold">{r.district}<span className="font-normal text-muted"> · {r.state}</span></span>
                <span className="num font-bold">{pct(r.p)}</span><Badge risk={r.risk}>{r.risk}</Badge></Link></li>))}
          </ul>
        </Card>
        <Card title="State table" sub="Sorted by average chance of failure" pad={false}>
          <div className="max-h-[360px] overflow-auto">
            <table className="t"><thead><tr><th>State</th><th>Districts</th><th>Red</th><th>Amber</th><th>At risk</th></tr></thead>
              <tbody>{states.map(s => (
                <tr key={s.name} onClick={() => setState(s.name === state ? null : s.name)} className={cx('cursor-pointer', state === s.name && 'bg-accent-s')}>
                  <td className="font-semibold">{s.name}</td><td className="num">{s.n}</td><td className="num">{s.red}</td><td className="num">{s.amber}</td><td className="num">{pct(s.atRisk)}</td></tr>))}</tbody></table>
          </div>
        </Card>
      </div>

      <Insight items={[
        `How far to trust it: on past years it caught ${pct(meta?.dev_recall_amber)} of real failures (2005–2015) and ${pct(meta?.holdout_recall_amber)} on 2016–2022, with many false alarms. Use it to decide where to look first.`,
        `2026 cannot be scored yet: district yields are not published. Last-year yield inputs are missing, so confidence is lower.`,
      ]} />
    </div>
  )
}
