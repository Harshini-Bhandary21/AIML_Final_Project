import { useMemo, useState } from 'react'
import { Card, PageHeader, Select, Insight, Field, Btn, JobLog, Badge } from '../components/ui'
import Chart, { palette } from '../components/Chart'
import { runJob } from '../lib/api'
import { useApi } from '../lib/hooks'
import MathBlock from '../components/MathBlock'

const ALL = ['holdout_random', 'kfold', 'stratified', 'group_district', 'group_year', 'forward']
export default function SplitCV() {
  const models = useApi<any>('/api/models', undefined, [])
  const [model, setModel] = useState('rf_clf'); const [task, setTask] = useState<'clf' | 'reg'>('clf')
  const [sel, setSel] = useState<string[]>(ALL); const [busy, setBusy] = useState(false); const [log, setLog] = useState<string[]>([]); const [res, setRes] = useState<any>(null)
  const list = (models.data?.models ?? []).filter((m: any) => m.task === task)
  const p = palette()
  const run = async () => {
    setBusy(true); setLog([]); setRes(null)
    try { const j = await runJob('/api/cv/compare', { task, model, strategies: sel }, e => e.type === 'status' && setLog(l => [...l, e.data.msg])); setRes(j.result) } catch {} finally { setBusy(false) }
  }
  const box = useMemo(() => res && {
    grid: { left: 56, right: 20, top: 30, bottom: 64 }, tooltip: { trigger: 'item' }, xAxis: { type: 'category', data: Object.values<any>(res.strategies).map(s => s.label), axisLabel: { interval: 0, rotate: 18 } }, yAxis: { type: 'value', name: res.metric, scale: true },
    series: [{ type: 'boxplot', data: Object.values<any>(res.strategies).map(s => { const v = s.folds.map((f: any) => f[`test_${res.metric}`]).sort((a: number, b: number) => a - b); const q = (t: number) => v[Math.min(v.length - 1, Math.max(0, Math.round(t * (v.length - 1))))]; return [v[0], q(0.25), q(0.5), q(0.75), v[v.length - 1]] }), itemStyle: { color: p.accent + '33', borderColor: p.accent } },
      { type: 'scatter', symbolSize: 8, itemStyle: { color: p.gold }, data: Object.values<any>(res.strategies).flatMap((s, i) => s.folds.map((f: any) => [i, f[`test_${res.metric}`]])) }] }, [res])
  const gap = useMemo(() => res && {
    grid: { left: 56, right: 20, top: 30, bottom: 64 }, tooltip: { trigger: 'axis' }, legend: { top: 0 }, xAxis: { type: 'category', data: Object.values<any>(res.strategies).map(s => s.label), axisLabel: { interval: 0, rotate: 18 } }, yAxis: { type: 'value', name: res.metric, scale: true },
    series: [{ name: 'train', type: 'bar', data: Object.values<any>(res.strategies).map(s => +s.train_mean.toFixed(3)), itemStyle: { color: p.muted + '99' } }, { name: 'test', type: 'bar', data: Object.values<any>(res.strategies).map(s => +s.mean.toFixed(3)), itemStyle: { color: p.accent } }] }, [res])
  return (
    <div className="space-y-6">
      <PageHeader step="E · Data splitting & cross-validation" title="Split & CV" lead="Six ways to split the data, side by side. The 2016–2022 holdout stays untouched."
        why="The split decides how honest the score is. Rows from one year share weather, so random splits cheat. Forward-chaining trains on the past and tests on the future, like real use." />
      <Card title="Configure" right={<Btn onClick={run} disabled={busy || !sel.length}>{busy ? 'Running…' : 'Run comparison'}</Btn>}>
        <div className="grid gap-4 md:grid-cols-3">
          <Field label="Task"><Select value={task} onChange={v => { setTask(v as any); setModel(v === 'clf' ? 'rf_clf' : 'ridge') }} options={[{ v: 'clf', l: 'Classification (failure)' }, { v: 'reg', l: 'Regression (yield anomaly %)' }]} /></Field>
          <Field label="Model"><Select value={model} onChange={setModel} options={list.map((m: any) => ({ v: m.key, l: m.label }))} /></Field>
          <div><span className="mb-1 block text-[12.5px] font-semibold text-muted">Strategies</span><div className="flex flex-wrap gap-1.5">{ALL.map(s => <button key={s} onClick={() => setSel(sel.includes(s) ? sel.filter(x => x !== s) : [...sel, s])} className={`rounded-full border px-2.5 py-1 text-[12px] font-semibold ${sel.includes(s) ? 'border-accent bg-accent-s text-accent-d' : 'border-rule text-muted'}`}>{models.data?.strategies?.[s] ?? s}</button>)}</div></div>
        </div>
        <JobLog lines={log} />
      </Card>
      {res && <>
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title={`Fold scores (${res.metric})`} sub={`${res.model} · ${res.n_rows.toLocaleString()} labelled rows, years ≤ 2015`}><Chart option={box} height={330} name="cv-box" /></Card>
          <Card title="Train vs test (over-fitting gap)" sub="Bigger gap = the model memorised the training folds"><Chart option={gap} height={330} name="cv-gap" /></Card>
        </div>
        <Card title="Comparison table" pad={false}><div className="overflow-auto"><table className="t"><thead><tr><th>Strategy</th><th>folds</th><th>mean {res.metric}</th><th>± sd</th><th>train mean</th><th>gap</th></tr></thead><tbody>
          {Object.entries<any>(res.strategies).map(([k, s]) => <tr key={k}><td className="font-semibold">{s.label} {k === 'forward' && <Badge>honest</Badge>}</td><td className="num">{s.folds.length}</td><td className="num">{s.mean.toFixed(3)}</td><td className="num">{s.sd.toFixed(3)}</td><td className="num">{s.train_mean.toFixed(3)}</td><td className="num">{s.gap.toFixed(3)}</td></tr>)}</tbody></table></div></Card>
        <Card title="Reading"><Insight items={res.comment} className="!mt-0" />
          <div className="mt-4 rounded-xl bg-tint p-4 text-[14px]"><b>Forward-chaining fold t:</b> <MathBlock display={false} tex={String.raw`\text{train on years } < t,\ \text{ test on years } \ge t`} /> Each block predicts only what was unknown at training time, like real use.</div></Card></>}
    </div>
  )
}
