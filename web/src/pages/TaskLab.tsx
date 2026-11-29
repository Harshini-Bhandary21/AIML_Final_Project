import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Card, PageHeader, Seg, Select, Skeleton, Insight, Field, Slider, Btn, JobLog, Badge, DataTable, Stat } from '../components/ui'
import Chart, { SERIES, palette } from '../components/Chart'
import MathBlock from '../components/MathBlock'
import { GraphGrid } from '../components/AlgoGraphs'
import { runJob, fmt, notify } from '../lib/api'
import { useApi } from '../lib/hooks'

type Task = 'clf' | 'reg'
type Spec = { name: string; type: string; default: number | string; min: number | null; max: number | null; log: boolean; choices: string[] | null }
const DEFAULT_OFF = ['late_stage', 'other']
const LADDER: Record<Task, string[]> = {
  clf: ['logreg', 'nb', 'knn_clf', 'dt_clf', 'rf_clf', 'et_clf', 'gb_clf', 'xgb_clf', 'lgb_clf', 'mlp_clf'],
  reg: ['linreg', 'ridge', 'lasso', 'knn_reg', 'dt_reg', 'rf_reg', 'gb_reg', 'xgb_reg', 'lgb_reg', 'mlp_reg'],
}
const MATH_KEYS: Record<Task, string[]> = {
  clf: ['logreg', 'nb', 'knn', 'svm', 'tree', 'rf', 'gb', 'mlp', 'voting', 'stacking', 'smote'],
  reg: ['linreg', 'ridge', 'lasso', 'enet', 'knn', 'svm', 'tree', 'rf', 'gb', 'mlp'],
}

export default function TaskLab({ task }: { task: Task }) {
  const isClf = task === 'clf'
  const [sp, setSp] = useSearchParams()                // deep links: ?tab=graphs&run=run3
  const [tab, setTabState] = useState<'train' | 'graphs' | 'compare' | 'maths' | 'critique'>((sp.get('tab') as any) || 'train')
  const setTab = (t: typeof tab) => { setTabState(t); setSp(p => { p.set('tab', t); return p }, { replace: true }) }
  const [sel, setSel] = useState<string>(sp.get('run') ?? (isClf ? 'champion' : ''))
  const [k, setK] = useState(0)
  const bump = () => setK(x => x + 1)
  const models = useApi<any>('/api/models', undefined, [])
  const runs = useApi<any>(`/api/runs?task=${task}`, undefined, [k, task])
  const list: any[] = runs.data?.runs ?? []
  useEffect(() => { if (!sel && list.length) setSel(list[list.length - 1].id) }, [list.length])
  // the standard models are pre-trained in the background after start-up: keep refreshing until they have all arrived
  const trained = list.filter(r => r.id !== 'champion').length
  useEffect(() => { if (trained >= 10) return; let n = 0; const h = setInterval(() => { if (++n > 25) clearInterval(h); else bump() }, 6000); return () => clearInterval(h) }, [trained >= 10])
  const goGraphs = (id: string) => { setSel(id); setTab('graphs') }
  return (
    <div className="space-y-6">
      <PageHeader step={isClf ? 'F · Classification (will the crop fail?)' : 'F · Regression (how big is the yield change?)'} title={isClf ? 'Classification' : 'Regression'}
        lead={isClf ? 'Will the crop fail (yield below 80% of normal)? Train 13 models, tune them, see their graphs.'
          : 'How big is the yield change (%)? Train 13 models and see their graphs. This is the harder task.'}
        why={isClf ? 'Fail or not is the decision insurers need. Only 14% of seasons fail, so we judge by PR-AUC and recall.'
          : 'Regression predicts the size of the shock. It shows the size is mostly unpredictable (R² ≈ 0), even though failure can be ranked.'} />
      <Seg value={tab} onChange={setTab} options={[{ v: 'train', l: 'Train & tune' }, { v: 'graphs', l: 'Algorithm graphs' }, { v: 'compare', l: 'Compare all models' }, { v: 'maths', l: 'Maths' }, { v: 'critique', l: 'Critical analysis' }]} />
      {tab === 'train' && <Trainer task={task} models={models.data} onDone={(id: string) => { bump(); setSel(id) }} goGraphs={goGraphs} />}
      {tab === 'graphs' && <Graphs task={task} list={list} sel={sel} setSel={setSel} onChanged={bump} />}
      {tab === 'compare' && <Compare task={task} list={list} k={k} onChanged={bump} />}
      {tab === 'maths' && <Maths task={task} models={models.data} />}
      {tab === 'critique' && <Critique task={task} list={list} />}
      <Leaderboard task={task} list={list} goGraphs={goGraphs} />
    </div>
  )
}

// ------------------------------------------------------------------------------------------ train
function Trainer({ task, models, onDone, goGraphs }: { task: Task; models: any; onDone: (id: string) => void; goGraphs: (id: string) => void }) {
  const isClf = task === 'clf'
  const [model, setModel] = useState(isClf ? 'rf_clf' : 'rf_reg'); const [params, setParams] = useState<Record<string, any>>({})
  const [groups, setGroups] = useState<string[] | null>(null); const [tuner, setTuner] = useState('none'); const [budget, setBudget] = useState(12)
  const [balance, setBalance] = useState('none'); const [trainEnd, setTrainEnd] = useState(2015); const [name, setName] = useState('')
  const [busy, setBusy] = useState(false); const [log, setLog] = useState<string[]>([]); const [trials, setTrials] = useState<any[]>([]); const [done, setDone] = useState<any>(null)
  const list: any[] = (models?.models ?? []).filter((m: any) => m.task === task)
  const spec = list.find(m => m.key === model)
  const gnames = Object.keys(models?.feature_groups ?? {})
  useEffect(() => { if (models && groups === null) setGroups(gnames.filter(g => !DEFAULT_OFF.some(o => g.startsWith(o)))) }, [models])
  useEffect(() => { setParams({}) }, [model])
  const p = palette()
  const val = (s: Spec) => params[s.name] ?? s.default
  const train = async (o?: { model: string; params?: Record<string, any>; tuner?: string; budget?: number }) => {
    if (o) { setModel(o.model); setParams(o.params ?? {}); setTuner(o.tuner ?? 'none') }
    setBusy(true); setLog([]); setTrials([]); setDone(null)
    try {
      const j = await runJob('/api/train', { task, model: o?.model ?? model, params: o ? (o.params ?? {}) : params, feature_groups: groups ?? [], tuner: o?.tuner ?? tuner, budget: o?.budget ?? budget, balance, train_end: trainEnd, name: name || undefined }, e => {
        if (e.type === 'status') setLog(l => [...l, e.data.msg])
        if (e.type === 'trial') { setTrials(t => [...t, e.data]); setLog(l => [...l, `trial ${e.data.trial}: score ${e.data.score.toFixed(3)} (best ${e.data.best.toFixed(3)})`]) }
      })
      setDone({ ...j.result, id: j.run_id }); onDone(j.run_id); notify(`Trained ${j.result.label}`)
    } catch {} finally { setBusy(false) }
  }
  const chart = useMemo(() => trials.length ? { grid: { left: 50, right: 16, top: 44, bottom: 34 }, tooltip: { trigger: 'axis' }, legend: { top: 0 }, xAxis: { type: 'category', data: trials.map(t => t.trial), name: 'trial' }, yAxis: { type: 'value', scale: true, name: isClf ? 'PR-AUC (inner CV)' : '−RMSE (inner CV)' },
    series: [{ name: 'trial score', type: 'scatter', symbolSize: 9, data: trials.map(t => +t.score.toFixed(4)), itemStyle: { color: p.accent } }, { name: 'best so far', type: 'line', step: 'end', data: trials.map(t => +t.best.toFixed(4)), lineStyle: { color: p.gold, width: 3 }, showSymbol: false }] } : null, [trials])
  const m = done?.metrics_test
  return (
    <div className="grid gap-5 lg:grid-cols-[380px_minmax(0,1fr)]">
      <Card title="Configuration" className="h-fit">
        <div className="space-y-4">
          <div><span className="mb-1.5 block text-[12.5px] font-semibold text-muted">One-click start</span>
            <div className="flex flex-wrap gap-1.5">{(isClf
              ? [{ l: 'Champion settings', o: { model: 'rf_clf', params: { n_estimators: 300, min_samples_leaf: 10, max_features: 0.2 } } }, { l: 'XGBoost + Optuna', o: { model: 'xgb_clf', tuner: 'optuna', budget: 12 } }, { l: 'Logistic baseline', o: { model: 'logreg' } }]
              : [{ l: 'Random forest', o: { model: 'rf_reg' } }, { l: 'XGBoost + Optuna', o: { model: 'xgb_reg', tuner: 'optuna', budget: 12 } }, { l: 'Ridge baseline', o: { model: 'ridge' } }]
            ).map(x => <button key={x.l} disabled={busy} onClick={() => train(x.o)} className="lift rounded-full border border-accent/40 bg-accent-s px-3 py-1 text-[12.5px] font-semibold text-accent-d disabled:opacity-50">⚡ {x.l}</button>)}</div></div>
          <Field label="Algorithm" hint={spec ? spec.family : ''}><Select value={model} onChange={setModel} options={list.map(m => ({ v: m.key, l: m.label }))} /></Field>
          {spec?.params.map((s: Spec) => s.type === 'cat'
            ? <Field key={s.name} label={s.name}><Seg value={String(val(s))} onChange={v => setParams({ ...params, [s.name]: v })} options={s.choices!.map(c => ({ v: c, l: c }))} /></Field>
            : <ParamSlider key={s.name} s={s} v={+val(s)} onChange={v => setParams({ ...params, [s.name]: v })} />)}
          <Field label="Feature groups" hint="Late-stage data is not known in time. Add it only to compare.">
            <div className="flex flex-wrap gap-1.5">{gnames.map(g => <button key={g} onClick={() => setGroups((groups ?? []).includes(g) ? (groups ?? []).filter(x => x !== g) : [...(groups ?? []), g])} className={`rounded-full border px-2.5 py-1 text-[12px] font-semibold ${(groups ?? []).includes(g) ? 'border-accent bg-accent-s text-accent-d' : 'border-rule text-muted'}`}>{g.split(' (')[0]} · {models.feature_groups[g].n}</button>)}</div></Field>
          <Field label="Hyper-parameter search" hint="Tuning uses training years only."><Seg value={tuner} onChange={setTuner} options={[{ v: 'none', l: 'none' }, { v: 'grid', l: 'Grid' }, { v: 'random', l: 'Random' }, { v: 'optuna', l: 'Optuna' }]} /></Field>
          {tuner !== 'none' && <Slider label="Trial budget" value={budget} onChange={setBudget} min={3} max={40} />}
          {isClf && <Field label="Class imbalance (~14% failures)"><Seg value={balance} onChange={setBalance} options={[{ v: 'none', l: 'none' }, { v: 'class_weight', l: 'class weight' }, { v: 'smote', l: 'SMOTE' }]} /></Field>}
          <Slider label="Train on years up to" value={trainEnd} onChange={setTrainEnd} min={2005} max={2021} fmtv={v => `${v} → test ${v + 1}–2022`} />
          <Field label="Name (optional)"><input value={name} maxLength={40} onChange={e => setName(e.target.value)} className="w-full rounded-xl border border-rule bg-card px-3 py-2 text-[14px]" placeholder="e.g. tuned, no history" /></Field>
          <Btn onClick={() => train()} disabled={busy}>{busy ? 'Training…' : 'Train model'}</Btn>
        </div>
      </Card>
      <div className="space-y-5">
        <Card title="Live progress" sub="Tuning trials appear here">
          {!busy && !done && !log.length && <p className="text-muted">Press <b>Train model</b>. A forest takes seconds. Optuna with 12 trials takes 20–40 s. Same settings return instantly. Then open <b>Algorithm graphs</b>.</p>}
          {chart && <Chart option={chart} height={240} name="tuning-trials" />}
          <JobLog lines={log} />
        </Card>
        {done && (
          <Card title={`${done.label} — result`} sub={`Trained ${done.n_train.toLocaleString()} rows · tested on ${done.n_test.toLocaleString()} unseen rows (${done.test_years[0]}–${done.test_years[1]}) · ${done.seconds}s`}
            right={<div className="flex gap-2"><Btn small kind="ghost" onClick={() => goGraphs(done.id)}>Algorithm graphs</Btn><Link to={`/evaluate?run=${done.id}`}><Btn small>Evaluate →</Btn></Link></div>}>
            <div className="grid gap-3 sm:grid-cols-4">
              {isClf ? <><Stat label="Test ROC-AUC" value={fmt(m['ROC-AUC'], 3)} sub={`train ${fmt(done.metrics_train['ROC-AUC'], 3)}`} /><Stat label="Test PR-AUC" value={fmt(m['PR-AUC'], 3)} sub={`base rate ${fmt(m.base_rate, 3)}`} /><Stat label="Brier" value={fmt(m.Brier, 3)} /><Stat label="Features" value={done.config.features} /></>
                : <><Stat label="Test RMSE" value={fmt(m.RMSE, 2)} sub={`train ${fmt(done.metrics_train.RMSE, 2)}`} /><Stat label="Test MAE" value={fmt(m.MAE, 2)} /><Stat label="Test R²" value={fmt(m.R2, 3)} sub="≈0 = no better than the mean" /><Stat label="Features" value={done.config.features} /></>}
            </div>
            {done.metrics_default_params_test && <Insight items={[isClf ? `Tuning, unseen years: PR-AUC ${fmt(done.metrics_default_params_test['PR-AUC'], 3)} → ${fmt(m['PR-AUC'], 3)}. Best settings: ${JSON.stringify(done.best_params)}.` : `Tuning, unseen years: RMSE ${fmt(done.metrics_default_params_test.RMSE, 2)} → ${fmt(m.RMSE, 2)}.`]} />}
            {isClf && done.metrics_train['PR-AUC'] - m['PR-AUC'] > 0.25 && <Insight items={[`Train PR-AUC ${fmt(done.metrics_train['PR-AUC'], 2)} vs test ${fmt(m['PR-AUC'], 2)}: the model memorised the training seasons.`]} />}
            {!isClf && m.R2 < 0.1 && <Insight items={[`R² = ${fmt(m.R2, 3)} on unseen years: almost nothing explained. See predicted vs actual.`]} />}
            {done.timed_out && <Insight items={['The 90 s limit ran out. Showing the best trial so far.']} />}
          </Card>)}
      </div>
    </div>
  )
}

function ParamSlider({ s, v, onChange }: { s: Spec; v: number; onChange: (v: number) => void }) {
  const lo = s.min!, hi = s.max!
  if (s.log) {
    const t = (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))
    return <Slider label={s.name} value={+(t * 100).toFixed(1)} min={0} max={100} step={0.5} onChange={x => { const r = Math.exp(Math.log(lo) + (x / 100) * (Math.log(hi) - Math.log(lo))); onChange(s.type === 'int' ? r : +r.toPrecision(3)) }} fmtv={() => (v < 0.01 ? v.toExponential(1) : v.toPrecision(3))} />
  }
  const isInt = s.type === 'int'
  return <Slider label={s.name} value={v} min={lo} max={hi} step={isInt ? 1 : (hi - lo) / 100} onChange={x => onChange(isInt ? Math.round(x) : +x.toFixed(3))} />
}

// ------------------------------------------------------------------------------------------ graphs
function Graphs({ task, list, sel, setSel, onChanged }: { task: Task; list: any[]; sel: string; setSel: (s: string) => void; onChanged: () => void }) {
  const [learn, setLearn] = useState(false)
  const g = useApi<any>(sel ? `/api/graphs/${sel}?learning=${learn}` : null, {}, [sel, learn])
  const [ladder, setLadder] = useState<string | null>(null)
  const trainAll = async () => {
    for (let i = 0; i < LADDER[task].length; i++) {
      const key = LADDER[task][i]; setLadder(`Training ${i + 1}/${LADDER[task].length}: ${key}`)
      try { const j = await runJob('/api/train', { task, model: key, params: {}, feature_groups: [], tuner: 'none', budget: 12, balance: 'none', train_end: 2015, seed: 42 }, () => {}); if (i === LADDER[task].length - 1) setSel(j.run_id) } catch {}
      onChanged()
    }
    setLadder(null); notify('All algorithms trained — pick any run to see its graphs')
  }
  return (
    <div className="space-y-5">
      <Card title="Graphs for each algorithm" sub="Live graphs on unseen test years. Each algorithm gets its own plots."
        right={<Btn small onClick={trainAll} disabled={!!ladder}>{ladder ?? 'Train all (≈1 min)'}</Btn>}>
        <div className="grid gap-4 md:grid-cols-[1fr_auto]">
          <Field label="Model run"><Select value={sel} onChange={setSel} options={list.length ? list.map(r => ({ v: r.id, l: `${r.id} · ${r.label}${r.name ? ` · ${r.name}` : ''}` })) : [{ v: '', l: 'No models yet. Press Train all.' }]} /></Field>
          <Field label="Learning curve (slow)"><Seg value={learn ? 'y' : 'n'} onChange={v => setLearn(v === 'y')} options={[{ v: 'n', l: 'off' }, { v: 'y', l: 'on' }]} /></Field>
        </div>
        {sel === 'champion' && <p className="mt-2 text-[13px] text-muted">Champion graphs: same settings, trained on 1990–2015, tested on 2016–2022.</p>}
      </Card>
      {!sel ? <Card><p className="text-muted">No model yet. Press <b>Train every algorithm</b>, or train one on the Train & tune tab.</p></Card> : g.error ? <div className="text-risk-red">{g.error}</div> : !g.data ? <Skeleton h={420} /> : (
        <><div className="flex flex-wrap items-center gap-2 text-[14px]"><Badge>{g.data.run.family}</Badge><b>{g.data.run.label}</b><span className="text-muted">tested on {g.data.run.test_years[0]}–{g.data.run.test_years[1]}</span></div><GraphGrid graphs={g.data.graphs} /></>)}
    </div>
  )
}

// ------------------------------------------------------------------------------------------ compare
function Compare({ task, list, k, onChanged }: { task: Task; list: any[]; k: number; onChanged: () => void }) {
  const ids = list.filter(r => r.id !== 'champion').map(r => r.id)
  const ov = useApi<any>(ids.length ? '/api/curves/overlay' : null, { task, runs: ids }, [ids.join(), k])
  const p = palette(); const d = ov.data
  const roc = useMemo(() => d?.roc && ({ grid: { left: 54, right: 16, top: 16, bottom: 84 }, tooltip: { trigger: 'axis' }, legend: { type: 'scroll', bottom: 0 }, xAxis: { type: 'value', name: 'false-positive rate', min: 0, max: 1, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'recall', min: 0, max: 1 },
    series: [...d.roc.map((s: any, i: number) => ({ name: s.name, type: 'line', data: s.x.map((x: number, j: number) => [x, s.y[j]]), showSymbol: false, lineStyle: { width: 2.5 }, itemStyle: { color: SERIES[i % 7] } })), { name: 'chance', type: 'line', data: [[0, 0], [1, 1]], showSymbol: false, lineStyle: { type: 'dashed', color: p.muted } }] }), [d])
  const pr = useMemo(() => d?.pr && ({ grid: { left: 54, right: 16, top: 16, bottom: 84 }, tooltip: { trigger: 'axis' }, legend: { type: 'scroll', bottom: 0 }, xAxis: { type: 'value', name: 'recall', min: 0, max: 1, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'precision', min: 0, max: 1 },
    series: d.pr.map((s: any, i: number) => ({ name: s.name, type: 'line', data: s.x.map((x: number, j: number) => [x, s.y[j]]), showSymbol: false, lineStyle: { width: 2.5 }, itemStyle: { color: SERIES[i % 7] } })) }), [d])
  const bars = useMemo(() => {
    if (!d?.table?.length) return null
    const rows = [...d.table].sort((a: any, b: any) => (task === 'clf' ? b['PR-AUC'] - a['PR-AUC'] : a.RMSE - b.RMSE))
    const key = task === 'clf' ? 'PR-AUC' : 'RMSE'
    return { grid: { left: 150, right: 30, top: 16, bottom: 30 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'value', name: key, scale: task === 'reg' }, yAxis: { type: 'category', inverse: true, data: rows.map((r: any) => r.model) },
      series: [{ type: 'bar', data: rows.map((r: any) => +r[key].toFixed(3)), itemStyle: { color: p.accent }, markLine: task === 'clf' ? { silent: true, symbol: 'none', data: [{ xAxis: rows[0].base_rate }], label: { formatter: 'chance (base rate)', position: 'insideEndTop' }, lineStyle: { color: p.gold, type: 'dashed' } } : undefined }] }
  }, [d])
  if (!ids.length) return <Card title="Compare all models"><p className="text-muted">The standard models train in the background after start-up (about a minute). They appear here by themselves. You can also train your own.</p></Card>
  if (!d) return <Skeleton h={420} />
  return (
    <div className="space-y-5">
      {task === 'clf' ? <div className="grid gap-5 lg:grid-cols-2"><Card title="ROC curves — all models" sub="Closer to top-left is better. Dashed = chance"><Chart option={roc} height={360} name="overlay-roc" /></Card><Card title="Precision–recall — all models" sub="Higher is better. Compare with chance"><Chart option={pr} height={360} name="overlay-pr" /></Card></div> : null}
      <Card title={task === 'clf' ? 'Unseen-test PR-AUC by algorithm' : 'Unseen-test RMSE by algorithm (lower is better)'}><Chart option={bars} height={Math.max(260, d.table.length * 34)} name="overlay-bars" />
        <Insight items={[task === 'clf'
          ? `Best PR-AUC: ${[...d.table].sort((a: any, b: any) => b['PR-AUC'] - a['PR-AUC'])[0].model} (${fmt([...d.table].sort((a: any, b: any) => b['PR-AUC'] - a['PR-AUC'])[0]['PR-AUC'], 3)}). Chance is ${fmt(d.table[0].base_rate, 3)}. Small gaps at the top are noise.`
          : `Lowest RMSE: ${[...d.table].sort((a: any, b: any) => a.RMSE - b.RMSE)[0].model} (${fmt([...d.table].sort((a: any, b: any) => a.RMSE - b.RMSE)[0].RMSE, 2)}). All models are near the error of always guessing the mean (R² ≈ 0).`]} /></Card>
      <Card title="Numbers" pad={false}><div className="p-3"><DataTable rows={d.table} /></div></Card>
    </div>
  )
}

// ------------------------------------------------------------------------------------------ maths
function Maths({ task, models }: { task: Task; models: any }) {
  const keys: string[] = MATH_KEYS[task].filter(k => models?.math?.[k])
  const [k, setK] = useState(task === 'clf' ? 'rf' : 'ridge')
  if (!models) return <Skeleton h={300} />
  const m = models.math[keys.includes(k) ? k : keys[0]]
  const used = (models.models as any[]).filter(x => x.math === (keys.includes(k) ? k : keys[0]) && x.task === task).map(x => x.label)
  return (
    <div className="grid gap-5 lg:grid-cols-[260px_minmax(0,1fr)]">
      <Card className="h-fit" pad={false}><ul className="p-2">{keys.map(x => <li key={x}><button onClick={() => setK(x)} className={`w-full rounded-xl px-3 py-2 text-left text-[14px] font-semibold ${k === x ? 'bg-accent-s text-accent-d' : 'hover:bg-tint'}`}>{models.math[x].title}</button></li>)}</ul></Card>
      <Card title={m.title} sub={m.intro}>
        <div className="space-y-2 overflow-x-auto rounded-xl bg-tint p-4">{m.formulas.map((f: string, i: number) => <MathBlock key={i} tex={f} />)}</div>
        <div className="mt-4 grid gap-3 md:grid-cols-2"><div className="rounded-xl border border-rule p-4 text-[14px]"><b className="text-accent-d">Why it is used here</b><p className="mt-1 text-muted">{m.why}</p></div>
          {m.cons && <div className="rounded-xl border border-rule p-4 text-[14px]"><b className="text-risk-red">Limitations</b><p className="mt-1 text-muted">{m.cons}</p></div>}</div>
        {used.length > 0 && <p className="mt-3 text-[13px] text-muted">Used by: {used.join(', ')}</p>}
      </Card>
    </div>
  )
}

// ------------------------------------------------------------------------------------------ critique
function Critique({ task, list }: { task: Task; list: any[] }) {
  const isClf = task === 'clf'
  const rows = list.filter(r => r.id !== 'champion' && r.metrics_test)
  const metric = isClf ? 'PR-AUC' : 'RMSE'
  const fam = (r: any) => (r.family.startsWith('Ensemble') ? 'Ensembles' : r.family === 'Tree' ? 'Single tree' : r.family === 'Linear' || r.family === 'Probabilistic' ? 'Linear / probabilistic' : 'Other')
  const groups: Record<string, any[]> = {}
  rows.forEach(r => (groups[fam(r)] ??= []).push(r))
  const best = (a: any[]) => a.reduce((x, y) => (isClf ? y.metrics_test[metric] > x.metrics_test[metric] : y.metrics_test[metric] < x.metrics_test[metric]) ? y : x)
  const tuned = rows.filter(r => r.metrics_default_params_test)
  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card title="What your runs say (live)" sub="Built from the models you trained">
        {rows.length < 2 ? <p className="text-muted">Train at least two models. This panel compares them.</p> :
          <div className="space-y-2">{Object.entries(groups).map(([g, a]) => { const b = best(a); return <div key={g} className="flex items-center justify-between rounded-xl border border-rule p-3 text-[14px]"><span><b>{g}</b> — best: {b.label}</span><Badge>{metric} {fmt(b.metrics_test[metric], 3)}</Badge></div> })}
            <Insight items={[isClf ? `Chance PR-AUC is ${fmt(rows[0].metrics_test.base_rate, 3)}.` : 'RMSE near the always-guess-the-mean error means no real skill.', ...(tuned.length ? tuned.map(t => `${t.label}: tuning moved ${metric} ${fmt(t.metrics_default_params_test[metric], 3)} → ${fmt(t.metrics_test[metric], 3)}.`) : ['Tune a model (Grid, Random or Optuna) to see the effect.'])]} /></div>}
      </Card>
      <Card title="Conclusions from the project's experiments" sub="Checked in the notebook (section F)">
        {isClf ? <ul className="space-y-2.5 text-[14.5px]">
          <li><b>Good models score about the same on unseen years</b> (PR-AUC 0.20–0.22, chance 0.10). Logistic regression is only a little behind. Gaps between ensembles are noise.</li>
          <li><b>Ensembles beat one tree. Naive Bayes is worst.</b> Averaging cuts variance. Naive Bayes wrongly assumes independent features.</li>
          <li><b>Tuning did not help.</b> Inner-CV scores rose, unseen scores did not (XGBoost 0.211 → 0.210).</li>
          <li><b>Nine other ideas failed too:</b> LightGBM, ensembles, recency weights, rank features, last-year weather, multi-year SPEI, state NDVI. The limit is the data, not the algorithm.</li>
          <li><b>Accuracy is not the headline.</b> “Always normal” is already 86–90% accurate. Use PR-AUC and recall.</li></ul>
          : <ul className="space-y-2.5 text-[14.5px]">
          <li><b>No regressor has real skill.</b> R² runs from about −0.13 (linear) to +0.02 (forest). The size of a shock is mostly noise.</li>
          <li><b>Trees do slightly better</b> (RMSE ≈ 22.0 vs 23.5). The gain is small.</li>
          <li><b>Classification works better.</b> Ranking which districts cross the −20% line needs only rough stress levels, not the exact change.</li>
          <li><b>Level vs shock.</b> Yield <i>level</i> follows district history (R² ≈ 0.80 in the first project). That is not weather skill.</li></ul>}
      </Card>
    </div>
  )
}

// ------------------------------------------------------------------------------------------ leaderboard
function Leaderboard({ task, list, goGraphs }: { task: Task; list: any[]; goGraphs: (id: string) => void }) {
  const isClf = task === 'clf'
  const metrics = isClf ? ['PR-AUC', 'ROC-AUC', 'Brier'] : ['RMSE', 'MAE', 'R2']
  const [metric, setMetric] = useState(metrics[0])
  const lowerBetter = ['RMSE', 'MAE', 'Brier'].includes(metric)
  const sorted = [...list].sort((a, b) => ((b.metrics_test?.[metric] ?? -9) - (a.metrics_test?.[metric] ?? -9)) * (lowerBetter ? -1 : 1))
  return (
    <Card title="Leaderboard" sub={isClf ? 'Models you trained (kept 24 h). Champion pinned.' : 'Models you trained (kept 24 h)'} right={<Seg value={metric} onChange={setMetric} options={metrics.map(v => ({ v, l: v === 'R2' ? 'R²' : v }))} />}>
      <DataTable rows={sorted.map(r => ({ id: r.id, model: r.label + (r.name ? ` · ${r.name}` : ''), tuner: r.config.tuner, balance: r.config.balance, features: r.config.features, 'train until': r.config.train_end, ...(isClf ? { 'PR-AUC': r.metrics_test['PR-AUC'], 'ROC-AUC': r.metrics_test['ROC-AUC'], Brier: r.metrics_test.Brier } : { RMSE: r.metrics_test.RMSE, MAE: r.metrics_test.MAE, 'R²': r.metrics_test.R2 }), seconds: r.seconds }))}
        cols={[{ k: 'id', f: (v: string) => <span className="flex gap-2"><Link className="font-semibold text-accent" to={`/evaluate?run=${v}`}>{v}</Link><button className="text-[12px] text-muted underline" onClick={() => goGraphs(v)}>graphs</button></span> }, { k: 'model' }, { k: 'tuner' }, ...(isClf ? [{ k: 'balance' }] : []), { k: 'features' }, { k: 'train until' }, ...(isClf ? [{ k: 'PR-AUC' }, { k: 'ROC-AUC' }, { k: 'Brier' }] : [{ k: 'RMSE' }, { k: 'MAE' }, { k: 'R²' }]), { k: 'seconds' }]} />
    </Card>
  )
}
