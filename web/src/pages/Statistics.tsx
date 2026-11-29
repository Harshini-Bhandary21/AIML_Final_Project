import { useMemo, useState } from 'react'
import { Card, PageHeader, Seg, Select, Skeleton, Insight, CsvBtn, Field } from '../components/ui'
import { useApi } from '../lib/hooks'
import { useColumns } from '../lib/store'
import { fmt } from '../lib/api'

const LABELS: Record<string, string> = { count: 'Count', missing_pct: 'Missing %', mean: 'Mean', median: 'Median', mode: 'Mode', std: 'Std dev', variance: 'Variance', min: 'Min', q1: 'Q1 (25%)', q3: 'Q3 (75%)', iqr: 'IQR', max: 'Max', range: 'Range', cv_pct: 'CV %', skew: 'Skewness', kurtosis: 'Kurtosis', outliers_iqr: 'Outliers (1.5×IQR)' }

export default function Statistics() {
  const cols = useColumns()
  const [vars, setVars] = useState<string[]>(['yield_kgha', 'mid_rain', 'mid_dry_spell', 'mid_heat_days', 'cum_mid_spei'])
  const [group, setGroup] = useState('none')
  const res = useApi<any>('/api/stats', { variables: vars, group }, [vars.join(), group], 150)
  const options = useMemo(() => (cols?.numeric ?? []).map((c: any) => ({ v: c.name, l: c.name })), [cols])
  const add = (v: string) => v && !vars.includes(v) && vars.length < 8 && setVars([...vars, v])
  const [focus, setFocus] = useState<string>('')
  const fv = focus && vars.includes(focus) ? focus : vars[0]
  const ready = !!res.data && vars.every(v => res.data.variables[v])      // response may lag behind the chosen variables
  const d = ready ? res.data.variables[fv] : undefined
  const rows = ready ? res.data.measures.map((m: string) => ({ measure: LABELS[m], ...Object.fromEntries(vars.map(v => [v, res.data.variables[v].overall[m]])) })) : []
  return (
    <div className="space-y-6">
      <PageHeader step="B · Descriptive statistics" title="Statistics" lead="17 numbers per variable. Split by state, zone, decade or irrigation. The notes are made from the live data."
        why="Stats show the data before modelling. Skewed data needs medians. Only 14% of seasons fail, so accuracy can mislead." />
      <Card>
        <div className="grid gap-4 md:grid-cols-[1fr_auto]">
          <div>
            <span className="mb-1 block text-[12.5px] font-semibold text-muted">Variables (up to 8)</span>
            <div className="flex flex-wrap gap-2">
              {vars.map(v => <button key={v} onClick={() => vars.length > 1 && setVars(vars.filter(x => x !== v))} className="rounded-full bg-accent-s px-3 py-1 text-[13px] font-semibold text-accent-d hover:opacity-80" title="Remove">{v} ✕</button>)}
              <div className="w-48"><Select value="" onChange={add} options={[{ v: '', l: '+ add variable' }, ...options.filter((o: any) => !vars.includes(o.v))]} /></div>
            </div>
          </div>
          <Field label="Group by"><Seg value={group} onChange={setGroup} options={['none', 'state', 'zone', 'decade', 'irrigation', 'failure'].map(g => ({ v: g, l: g }))} /></Field>
        </div>
      </Card>
      <Card title="Statistical summary" sub="Overall values for the selected variables" right={ready && <CsvBtn name="summary.csv" rows={rows} />} pad={false}>
        {!ready ? <div className="p-5"><Skeleton h={300} /></div> :
          <div className="overflow-auto"><table className="t"><thead><tr><th>Measure</th>{vars.map(v => <th key={v}>{v}</th>)}</tr></thead>
            <tbody>{rows.map((r: any) => <tr key={r.measure}><td className="font-semibold">{r.measure}</td>{vars.map(v => <td key={v} className="num">{r[v] === null || r[v] === undefined ? '–' : Math.abs(r[v]) >= 1000 ? Math.round(r[v]).toLocaleString() : fmt(r[v], r.measure === 'Count' || r.measure.startsWith('Outl') ? 0 : 2)}</td>)}</tr>)}</tbody></table></div>}
      </Card>
      {ready && (
        <Card title={`Inferences — ${fv}`} sub={res.data.variables[fv]?.meta?.description + (res.data.variables[fv]?.meta?.unit ? ` (${res.data.variables[fv].meta.unit})` : '')}
          right={<div className="w-44"><Select value={fv} onChange={setFocus} options={vars.map(v => ({ v, l: v }))} /></div>}>
          <Insight items={d?.inference} className="!mt-0" />
          {d?.groups && (
            <div className="mt-4 overflow-auto"><table className="t"><thead><tr><th>{group}</th><th>n</th><th>mean</th><th>median</th><th>std</th><th>min</th><th>max</th><th>skew</th></tr></thead>
              <tbody>{Object.entries(d.groups).map(([g, s]: any) => <tr key={g}><td className="font-semibold">{g}</td><td className="num">{s.count}</td><td className="num">{fmt(s.mean, 2)}</td><td className="num">{fmt(s.median, 2)}</td><td className="num">{fmt(s.std, 2)}</td><td className="num">{fmt(s.min, 2)}</td><td className="num">{fmt(s.max, 2)}</td><td className="num">{fmt(s.skew, 2)}</td></tr>)}</tbody></table></div>)}
        </Card>
      )}
      <Card title="How to read it">
        <ul className="grid gap-2 text-[14px] text-muted sm:grid-cols-2">
          <li><b className="text-ink">Mean vs median:</b> a gap means skew. Use the median.</li>
          <li><b className="text-ink">CV (std/mean):</b> spread you can compare across units.</li>
          <li><b className="text-ink">Skew / kurtosis:</b> shape and tails. Heavy tails = extreme seasons.</li>
          <li><b className="text-ink">Outliers:</b> kept. Extreme weather is what we want to predict.</li>
        </ul>
      </Card>
    </div>
  )
}
