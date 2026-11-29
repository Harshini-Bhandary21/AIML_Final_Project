import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Card, PageHeader, Seg, Select, Skeleton, Insight, Field, Slider, Stat, DataTable, CsvBtn, Btn } from '../components/ui'
import Chart, { palette } from '../components/Chart'
import { api, fmt, pct } from '../lib/api'
import { useApi } from '../lib/hooks'

export default function Evaluate() {
  const [sp, setSp] = useSearchParams()
  const runs = useApi<any>('/api/runs', undefined, [])
  const rid = sp.get('run') ?? 'champion'
  const [thr, setThr] = useState(0.2)
  const [span, setSpan] = useState<'hold' | 'dev'>('hold')
  const list: any[] = runs.data?.runs ?? []
  const run = list.find(r => r.id === rid)
  const isClf = run ? run.task === 'clf' : true
  const body = { threshold: thr, ...(rid === 'champion' ? (span === 'hold' ? { year_min: 2016, year_max: 2022 } : { year_min: 2005, year_max: 2015 }) : {}) }
  const ev = useApi<any>(`/api/evaluate/${rid}`, body, [rid, thr, span], 150)
  const d = ev.data
  const p = palette()

  const cm = d?.confusion
  const rocOpt = useMemo(() => d?.curves && ({ grid: { left: 46, right: 14, top: 20, bottom: 40 }, tooltip: {}, xAxis: { type: 'value', name: 'false-positive rate', min: 0, max: 1, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'recall', min: 0, max: 1 },
    series: [{ type: 'line', data: d.curves.roc.fpr.map((x: number, i: number) => [x, d.curves.roc.tpr[i]]), showSymbol: false, lineStyle: { color: p.accent, width: 3 }, areaStyle: { color: p.accent + '22' } },
      { type: 'line', data: [[0, 0], [1, 1]], showSymbol: false, lineStyle: { color: p.muted, type: 'dashed' } },
      { type: 'scatter', symbolSize: 12, itemStyle: { color: p.gold, borderColor: '#000', borderWidth: 1 }, data: [[cm.fpr, cm.recall]], name: 'threshold' }] }), [d])
  const prOpt = useMemo(() => d?.curves && ({ grid: { left: 46, right: 14, top: 20, bottom: 40 }, tooltip: {}, xAxis: { type: 'value', name: 'recall', min: 0, max: 1, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'precision', min: 0, max: 1 },
    series: [{ type: 'line', data: d.curves.pr.recall.map((x: number, i: number) => [x, d.curves.pr.precision[i]]), showSymbol: false, lineStyle: { color: p.accent, width: 3 } },
      { type: 'line', data: [[0, d.curves.pr.base_rate], [1, d.curves.pr.base_rate]], showSymbol: false, lineStyle: { color: p.muted, type: 'dashed' }, name: 'no-skill (base rate)' },
      { type: 'scatter', symbolSize: 12, itemStyle: { color: p.gold, borderColor: '#000', borderWidth: 1 }, data: [[cm.recall, cm.precision]] }] }), [d])
  const calOpt = useMemo(() => d?.curves && ({ grid: { left: 46, right: 14, top: 20, bottom: 40 }, tooltip: {}, xAxis: { type: 'value', name: 'predicted probability', min: 0, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'observed failure rate', min: 0 },
    series: [{ type: 'line', data: d.curves.calibration.pred.map((x: number, i: number) => [x, d.curves.calibration.true[i]]), symbol: 'circle', symbolSize: 8, lineStyle: { color: p.accent, width: 3 } }, { type: 'line', data: [[0, 0], [0.8, 0.8]], showSymbol: false, lineStyle: { color: p.muted, type: 'dashed' }, name: 'perfect' }] }), [d])
  const yearOpt = useMemo(() => d?.by_year && isClf && ({ grid: { left: 50, right: 50, top: 34, bottom: 34 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: d.by_year.map((r: any) => r.year) },
    yAxis: { type: 'value', min: 0, max: 1, axisLabel: { formatter: (v: number) => `${v * 100}%` } },
    series: [{ name: 'actual failure rate', type: 'bar', data: d.by_year.map((r: any) => +r.failure_rate.toFixed(3)), itemStyle: { color: p.muted + '88' } }, { name: 'flagged (≥ threshold)', type: 'line', data: d.by_year.map((r: any) => +r.flagged.toFixed(3)), lineStyle: { color: p.accent, width: 3 } }, { name: 'recall', type: 'line', data: d.by_year.map((r: any) => +r.recall.toFixed(3)), lineStyle: { color: p.red, width: 3 } }] }), [d])
  const regOpt = useMemo(() => d?.residuals && ({ grid: { left: 50, right: 14, top: 20, bottom: 40 }, tooltip: {}, xAxis: { type: 'value', name: 'predicted anomaly %', scale: true, nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'actual anomaly %', scale: true },
    series: [{ type: 'scatter', symbolSize: 5, data: d.residuals.pred.map((x: number, i: number) => [x, d.residuals.true[i]]), itemStyle: { color: p.accent, opacity: 0.45 } }, { type: 'line', data: [[-60, -60], [40, 40]], showSymbol: false, lineStyle: { color: p.gold, type: 'dashed' }, name: 'perfect' }] }), [d])
  const resHist = useMemo(() => d?.residuals && ({ grid: { left: 50, right: 14, top: 20, bottom: 30 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: d.residuals.hist.edges.slice(0, -1).map((e: number) => e.toFixed(0)) }, yAxis: { type: 'value' }, series: [{ type: 'bar', data: d.residuals.hist.counts, itemStyle: { color: p.accent } }] }), [d])

  return (
    <div className="space-y-6">
      <PageHeader step="G · Model evaluation" title="Evaluate" lead="Test any model on years it never saw. Move the threshold and watch the numbers change."
        why="One accuracy number hides too much. With 14% failures, “always normal” is 86% accurate. So we show the confusion matrix, curves, errors by year and state, and a model comparison." />
      <Card>
        <div className="grid gap-4 md:grid-cols-3">
          <Field label="Model run"><Select value={rid} onChange={v => setSp({ run: v })} options={list.map(r => ({ v: r.id, l: `${r.id} · ${r.label}${r.name ? ` · ${r.name}` : ''}` }))} /></Field>
          {rid === 'champion' && <Field label="Years"><Seg value={span} onChange={setSpan} options={[{ v: 'hold', l: 'Unseen 2016–2022' }, { v: 'dev', l: 'Dev test 2005–2015' }]} /></Field>}
          {isClf && <Slider label="Alert threshold on P(failure)" value={thr} onChange={setThr} min={0.05} max={0.8} step={0.01} fmtv={v => v.toFixed(2)} />}
        </div>
      </Card>
      {ev.error ? <div className="rounded-xl border border-risk-red p-4">{ev.error}</div> : !d ? <Skeleton h={420} /> : isClf ? <>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <Stat label="ROC-AUC" value={fmt(d.scores['ROC-AUC'], 3)} sub={`95% CI ${fmt(d.ci['ROC-AUC'][0], 2)}–${fmt(d.ci['ROC-AUC'][1], 2)}`} />
          <Stat label="PR-AUC" value={fmt(d.scores['PR-AUC'], 3)} sub={`CI ${fmt(d.ci['PR-AUC'][0], 2)}–${fmt(d.ci['PR-AUC'][1], 2)} · base ${fmt(d.scores.base_rate, 2)}`} />
          <Stat label="Recall" value={pct(cm.recall)} sub="of real failures flagged" tone={cm.recall > 0.6 ? 'green' : undefined} />
          <Stat label="Precision" value={pct(cm.precision)} sub="of flags that were real" />
          <Stat label="Accuracy" value={pct(cm.accuracy, 1)} sub="see note below" />
        </div>
        <Insight items={[d.accuracy_note, `${d.n.toLocaleString()} seasons from ${d.years[0]}–${d.years[1]}.`]} />
        <div className="grid gap-4 lg:grid-cols-[360px_minmax(0,1fr)]">
          <Card title="Confusion matrix" sub={`threshold ${cm.threshold.toFixed(2)}`}>
            <div className="grid grid-cols-[auto_1fr_1fr] gap-1.5 text-center text-[13px]">
              <div /><div className="font-semibold text-muted">predicted normal</div><div className="font-semibold text-muted">predicted failure</div>
              <div className="flex items-center font-semibold text-muted [writing-mode:vertical-rl] rotate-180">actual normal</div>
              <Cell v={cm.tn} label="true negative" tone="ok" /><Cell v={cm.fp} label="false alarm" tone="warn" />
              <div className="flex items-center font-semibold text-muted [writing-mode:vertical-rl] rotate-180">actual failure</div>
              <Cell v={cm.fn} label="MISSED failure" tone="bad" /><Cell v={cm.tp} label="true positive" tone="ok" />
            </div>
            <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-[13.5px]"><span>Specificity</span><b className="num text-right">{pct(cm.specificity, 1)}</b><span>F1</span><b className="num text-right">{fmt(cm.f1, 3)}</b><span>Share of districts flagged</span><b className="num text-right">{pct(cm.flagged_share, 1)}</b><span>False-alarm rate</span><b className="num text-right">{pct(cm.fpr, 1)}</b></div>
          </Card>
          <div className="grid gap-4 md:grid-cols-3">
            <Card title="ROC curve" sub={`AUC ${fmt(d.scores['ROC-AUC'], 3)}`}><Chart option={rocOpt} height={250} name="roc" /></Card>
            <Card title="Precision–recall" sub={`AP ${fmt(d.scores['PR-AUC'], 3)}`}><Chart option={prOpt} height={250} name="pr" /></Card>
            <Card title="Calibration" sub={`Brier ${fmt(d.scores.Brier, 3)}`}><Chart option={calOpt} height={250} name="calibration" /></Card>
          </div>
        </div>
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title="Performance by year" sub="Is the model stable across seasons?"><Chart option={yearOpt} height={300} name="by-year" /><Insight items={[`Recall swings from ${pct(Math.min(...d.by_year.filter((r: any) => r.failure_rate > 0).map((r: any) => r.recall)))} to ${pct(Math.max(...d.by_year.map((r: any) => r.recall)))} across years. Do not trust a single year.`]} /></Card>
          <Card title="Performance by state" sub="Largest states first" right={<CsvBtn name="by_state.csv" rows={d.by_state} />}><DataTable rows={d.by_state.map((r: any) => ({ state: r.state, n: r.n, 'failure rate': r.failure_rate, recall: r.recall, precision: r.precision, 'ROC-AUC': r.roc_auc }))} /></Card>
        </div>
        <Importance rid={rid} />
        <Compare rid={rid} list={list} thr={thr} />
        <Strengths />
      </> : <>
        <div className="grid gap-3 sm:grid-cols-4"><Stat label="RMSE" value={fmt(d.scores.RMSE, 2)} sub="anomaly % points" /><Stat label="MAE" value={fmt(d.scores.MAE, 2)} /><Stat label="MSE" value={fmt(d.scores.MSE, 0)} /><Stat label="R²" value={fmt(d.scores.R2, 3)} sub={`mean-only baseline RMSE ${fmt(d.baseline_rmse, 2)}`} /></div>
        <div className="grid gap-4 lg:grid-cols-2"><Card title="Predicted vs actual"><Chart option={regOpt} height={300} name="pred-actual" /></Card><Card title="Residual distribution"><Chart option={resHist} height={300} name="residuals" /></Card></div>
        <Insight items={[d.scores.R2 < 0.1 ? `R² = ${fmt(d.scores.R2, 3)}: barely better than the average. The size of the change is mostly noise. Use failure classification instead.` : `R² = ${fmt(d.scores.R2, 2)}.`]} />
        <Importance rid={rid} />
      </>}
    </div>
  )
}

const Cell = ({ v, label, tone }: { v: number; label: string; tone: 'ok' | 'warn' | 'bad' }) => (
  <div className={`rounded-xl p-3 ${tone === 'ok' ? 'bg-green-s' : tone === 'warn' ? 'bg-amber-s' : 'bg-red-s'}`}><div className="display num text-2xl font-extrabold">{v.toLocaleString()}</div><div className="text-[11.5px] text-muted">{label}</div></div>
)

function Importance({ rid }: { rid: string }) {
  const [go, setGo] = useState(false)
  const [d, setD] = useState<any>(null)
  useEffect(() => { setD(null); setGo(false) }, [rid])
  useEffect(() => { if (go) api(`/api/explain/${rid}`, {}).then(setD).catch(() => setGo(false)) }, [go, rid])
  const p = palette()
  const opt = d && { grid: { left: 150, right: 20, top: 10, bottom: 26 }, tooltip: {}, xAxis: { type: 'value' }, yAxis: { type: 'category', inverse: true, data: d.items.slice(0, 14).map((i: any) => i.feature) },
    series: [{ type: 'bar', data: d.items.slice(0, 14).map((i: any) => +i.importance.toFixed(4)), itemStyle: { color: p.accent } }] }
  return (
    <Card title="What drives the predictions" sub={d ? d.method : 'SHAP (trees), coefficients (linear), permutation (others)'} right={!go && <Btn small onClick={() => setGo(true)}>Compute</Btn>}>
      {!go ? <p className="text-muted">Takes a few seconds.</p> : !d ? <Skeleton h={280} /> : <><Chart option={opt} height={340} name="importance" />
        <Insight items={[`Top drivers: ${d.items.slice(0, 4).map((i: any) => i.feature).join(', ')}. ${d.items.slice(0, 6).some((i: any) => /hist|lag|te_|fail_last/.test(i.feature)) ? 'Past failures rank high: a district that failed before tends to fail again. Weather decides which years tip over.' : ''}`]} /></>}
    </Card>
  )
}

function Compare({ rid, list, thr }: { rid: string; list: any[]; thr: number }) {
  const others = list.filter(r => r.id !== rid && r.task === 'clf')
  const [b, setB] = useState('')
  const r = useApi<any>(b && list.find(x => x.id === rid)?.task === 'clf' ? '/api/compare' : null, { a: rid, b, threshold: thr }, [rid, b, thr], 200)
  const d = r.data
  return (
    <Card title="Compare with another model" sub="Same unseen seasons, paired bootstrap + McNemar test" right={<div className="w-64"><Select value={b} onChange={setB} options={[{ v: '', l: 'Choose a run…' }, ...others.map(o => ({ v: o.id, l: `${o.id} · ${o.label}` }))]} /></div>}>
      {!b ? <p className="text-muted">Train another model on the Classification page, then pick it here.</p> : r.error ? <p className="text-risk-red">{r.error}</p> : !d ? <Skeleton h={120} /> : (
        <div className="space-y-3">
          <div className="grid gap-3 sm:grid-cols-2"><Stat label={`A · ${d.a.label}`} value={fmt(d.a.scores['PR-AUC'], 3)} sub={`PR-AUC · ROC ${fmt(d.a.scores['ROC-AUC'], 3)}`} /><Stat label={`B · ${d.b.label}`} value={fmt(d.b.scores['PR-AUC'], 3)} sub={`PR-AUC · ROC ${fmt(d.b.scores['ROC-AUC'], 3)}`} /></div>
          <Insight items={[`PR-AUC gap (B − A): ${fmt(d.pr_auc_diff_ci[0], 3)} to ${fmt(d.pr_auc_diff_ci[1], 3)}. ${d.pr_significant ? 'A real difference.' : 'Not a real difference (range includes 0).'}`,
            `ROC-AUC gap: ${fmt(d.roc_auc_diff_ci[0], 3)} to ${fmt(d.roc_auc_diff_ci[1], 3)}. ${d.roc_significant ? 'A real difference.' : 'Not a real difference.'}`,
            `McNemar at ${thr.toFixed(2)}: A-only right ${d.mcnemar.a_only_correct}, B-only right ${d.mcnemar.b_only_correct}, p = ${d.mcnemar.p_value.toFixed(3)}. ${d.mcnemar.p_value < 0.05 ? 'The models decide differently.' : 'No sign they differ.'}`]} /></div>)}
    </Card>
  )
}

function Strengths() {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Card title="Strengths"><ul className="list-disc space-y-1.5 pl-5 text-[14.5px]"><li>Real insurance rule as the label.</li><li>Early: uses only data known by 15 September.</li><li>Honest tests: past-to-future splits and an untouched holdout.</li><li>Clear reasons for each district (SHAP).</li><li>Flags about 8 in 10 real failures on 2005–2015.</li></ul></Card>
      <Card title="Limitations"><ul className="list-disc space-y-1.5 pl-5 text-[14.5px]"><li>On 2016–2022 it catches only about half of real failures, with many false alarms.</li><li>District averages hide single-field failures. No soil, pest or flood data.</li><li>Growth stages use fixed dates. Other sowing dates are approximate.</li><li>2023–2026 yields are not published, so those forecasts cannot be scored.</li><li>The size of a yield change is almost unpredictable (R² ≈ 0).</li></ul></Card>
    </div>
  )
}
