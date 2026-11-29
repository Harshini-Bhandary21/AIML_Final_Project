import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ArrowRight, Wheat } from 'lucide-react'
import { Card, Btn, Skeleton, Badge, Insight, cx } from '../components/ui'
import Chart, { palette } from '../components/Chart'
import { CountUp, RiceHeroArt, StageArt, stageLabel } from '../components/Art'
import DataInUse from '../components/DataInUse'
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
  const season = useApi<any>('/api/season/2026', undefined, [])
  const [state, setState] = useState<string | null>(null)
  const nav = useNavigate()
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
      <section className="aurora reveal grid items-center gap-6 overflow-hidden rounded-[22px] border border-rule bg-gradient-to-br from-tint via-accent-s to-gold-s p-6 sm:p-8 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,.9fr)]">
        <div>
          <div className="flex flex-wrap items-center gap-2 text-[13px] font-bold">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-gold px-3 py-1 text-[#241904]"><Wheat size={14} /> Crop: Rice (kharif)</span>
            <span className="rounded-full bg-card/80 px-3 py-1 text-accent-d">Season 2026 · forecast</span>
            <span className="rounded-full bg-card/80 px-3 py-1 text-accent-d">{meta?.districts ?? 480} districts · {meta?.states ?? 20} states</span>
          </div>
          <h1 className="display mt-3 max-w-3xl text-3xl font-extrabold sm:text-5xl">Where will rice fail in 2026?</h1>
          <p className="mt-3 max-w-xl text-[16.5px] text-muted">
            {worst ? <><b className="text-ink">{worst.name}</b> is the highest-risk state: {worst.red} of {worst.n} districts are Red. </> : null}
            Risk = chance that yield falls below 80% of normal.
          </p>
          <div className="mt-5 flex flex-wrap items-center gap-3">
            <Link to="/predict"><Btn>Check my field <ArrowRight size={16} /></Btn></Link>
            {counts && <div className="flex gap-2 text-[14px] font-bold"><span className="rounded-full bg-risk-red px-3 py-1 text-white">{counts.Red} Red</span><span className="rounded-full bg-risk-amber px-3 py-1 text-[#241904]">{counts.Amber} Amber</span><span className="rounded-full bg-risk-green px-3 py-1 text-white">{counts.Green} Green</span></div>}
          </div>
        </div>
        <RiceHeroArt className="hidden w-full rounded-[22px] shadow-lg lg:block" />
      </section>

      {season.data ? <SeasonStory d={season.data} /> : <div className="space-y-3"><Skeleton h={36} /><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">{[0, 1, 2, 3].map(i => <Skeleton key={i} h={104} />)}</div></div>}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <Card title={state ? `Risk map · ${state}` : 'Risk map · all states'} sub="Click a district to open it. Scroll to zoom."
          right={state ? <Btn kind="ghost" small onClick={() => setState(null)}>Show all</Btn> : undefined}>
          {map.loading && !map.data ? <Skeleton h={520} /> : <RiskMap values={values} onPick={code => nav(`/predict?d=${code}`)} height={520} name="risk-map-2026" />}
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

      <DataInUse />

      <Insight items={[
        `How far to trust it: on past years it caught ${pct(meta?.dev_recall_amber)} of real failures (2005–2015) and ${pct(meta?.holdout_recall_amber)} on 2016–2022, with many false alarms. Use it to decide where to look first.`,
        `2026 cannot be scored yet: district yields are not published. Last-year yield inputs are missing, so confidence is lower.`,
      ]} />
    </div>
  )
}


/** How the 2026 season unfolded: real weekly rain vs normal, by growth stage, plus similar past years. */
function SeasonStory({ d }: { d: any }) {
  const p = palette()
  const dep = d.rain_departure_to_15sep_pct as number
  const pre = d.stages[0], worstStage = [...d.stages].sort((a: any, b: any) => a.departure_pct - b.departure_pct)[0]
  const weeks = d.weekly.labels.map((_: string, i: number) => { const t = new Date(2026, 5, 1 + i * 7); return `${t.getDate()} ${t.toLocaleString('en', { month: 'short' })}` })
  const band = (a: number, b: number, c: string) => [{ xAxis: weeks[a], itemStyle: { color: c } }, { xAxis: weeks[Math.min(b, weeks.length - 1)] }]
  const chart = {
    grid: { left: 48, right: 16, top: 40, bottom: 30 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: weeks, boundaryGap: false }, yAxis: { type: 'value', name: 'mm / week' },
    series: [
      { name: `Normal (${d.baseline_years[0]}–${d.baseline_years[1]})`, type: 'line', data: d.weekly.normal.map((v: number) => +v.toFixed(1)), showSymbol: false, smooth: true, lineStyle: { color: p.muted, type: 'dashed', width: 2 } },
      { name: '2026', type: 'line', data: d.weekly.season.map((v: number | null) => (v == null ? null : +v.toFixed(1))), smooth: true, symbolSize: 6, lineStyle: { color: p.accent, width: 4 }, itemStyle: { color: p.accent }, areaStyle: { color: p.accent + '33' },
        markArea: { silent: true, data: [band(0, 4, p.gold + '14'), band(4, 9, p.accent + '10'), band(9, 15, p.gold + '14'), band(15, 20, p.accent + '10')] } },
    ],
  }
  const tile = (label: string, node: React.ReactNode, sub: string, tone?: string) => (
    <div className="reveal lift rounded-xl border border-rule bg-card p-4">
      <div className="text-[12px] font-semibold uppercase tracking-wide text-muted">{label}</div>
      <div className={cx('display num mt-1 text-[28px] font-extrabold', tone)}>{node}</div><div className="mt-0.5 text-[12.5px] text-muted">{sub}</div>
    </div>)
  return (
    <section className="space-y-4">
      <div className="flex items-end justify-between"><h2 className="display text-2xl font-extrabold">How the 2026 season unfolded</h2><span className="text-[12.5px] text-muted">Weather to 31 Oct 2026 · normal = {d.baseline_years[0]}–{d.baseline_years[1]} average</span></div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {tile('Rain to 15 Sep', <CountUp value={dep} decimals={1} suffix="%" />, 'vs normal, all districts', dep < -5 ? 'text-risk-red' : dep > 5 ? 'text-risk-green' : undefined)}
        {tile('Slowest stage', <>{stageLabel(worstStage.stage)}</>, `${worstStage.departure_pct.toFixed(0)}% rain vs normal`, 'text-risk-amber')}
        {tile('Districts much drier', <CountUp value={d.dry_share * 100} decimals={1} suffix="%" />, `${d.dry_rank}${['st', 'nd', 'rd'][d.dry_rank - 1] ?? 'th'} driest of ${d.n_years} seasons (20%+ below own average)`)}
        {tile('Driest state (rain)', <>{d.driest_states[0].state}</>, `${d.driest_states[0].departure_pct.toFixed(0)}% rain vs normal. Risk also uses history and irrigation.`, 'text-risk-red')}
      </div>
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <Card title="Weekly rain, 2026 vs normal" sub="National average. Bands = rice growth stages.">
          <div className="mb-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {d.stages.map((s: any) => (
              <div key={s.stage} className="flex items-center gap-2 rounded-xl bg-tint p-2"><StageArt stage={s.stage} size={40} />
                <div className="min-w-0 text-[12px] leading-tight"><b className="block truncate">{stageLabel(s.stage)}</b><span className={cx('num font-bold', s.departure_pct < -10 ? 'text-risk-red' : s.departure_pct > 10 ? 'text-risk-green' : 'text-muted')}>{s.departure_pct > 0 ? '+' : ''}{s.departure_pct.toFixed(0)}%</span></div></div>))}
          </div>
          <Chart option={chart} height={260} name="season-2026-weekly" />
          <Insight items={[`${pre.departure_pct < -20 ? `A slow start: ${stageLabel(pre.stage)} rain was ${Math.abs(pre.departure_pct).toFixed(0)}% below normal. ` : ''}Rain to 15 Sep was ${Math.abs(dep).toFixed(1)}% ${dep < 0 ? 'below' : 'above'} normal.`]} />
        </Card>
        <Card title="Years that looked like 2026" sub="Closest in dry-district share and rain. Context only.">
          <ul className="space-y-3">
            {d.similar_years.map((y: any) => (
              <li key={y.year} className="rounded-xl border border-rule p-3">
                <div className="flex items-center justify-between"><b className="display text-lg">{y.year}</b><span className="text-[12.5px] text-muted">rain {y.rain_departure_pct > 0 ? '+' : ''}{y.rain_departure_pct.toFixed(0)}% · {(y.dry_share * 100).toFixed(0)}% of districts dry</span></div>
                <div className="mt-2 h-2.5 overflow-hidden rounded-full bg-tint"><div className="h-full rounded-full bg-risk-red transition-all duration-700" style={{ width: `${Math.min(100, y.failure_rate * 100 * 2.5)}%` }} /></div>
                <div className="mt-1 text-[12.5px]"><b className="num">{(y.failure_rate * 100).toFixed(0)}%</b> of districts failed that year</div></li>))}
          </ul>
          <Insight items={[`Similar weather, very different outcomes (${Math.min(...d.similar_years.map((y: any) => y.failure_rate * 100)).toFixed(0)}–${Math.max(...d.similar_years.map((y: any) => y.failure_rate * 100)).toFixed(0)}% failed). Weather alone does not decide. That is why district history and irrigation matter.`]} />
        </Card>
      </div>
    </section>
  )
}
