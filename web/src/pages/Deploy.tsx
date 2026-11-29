import { useEffect, useMemo, useState } from 'react'
import { Activity, Scale, ShieldCheck, Server, Layers } from 'lucide-react'
import { Card, PageHeader, Stat, Skeleton, Insight, Seg } from '../components/ui'
import Chart, { palette } from '../components/Chart'
import { useApi } from '../lib/hooks'
import { fmt, pct } from '../lib/api'

export default function Deploy() {
  const [tick, setTick] = useState(0)
  useEffect(() => { const h = setInterval(() => setTick(t => t + 1), 5000); return () => clearInterval(h) }, [])
  const ops = useApi<any>('/api/ops/summary', undefined, [tick])
  const drift = useApi<any>('/api/monitor/drift?year=2026', undefined, [])
  const fair = useApi<any>('/api/monitor/fairness', undefined, [])
  const fb = useApi<any>('/api/feedback/stats', undefined, [tick])
  const o = ops.data; const p = palette()
  const [fview, setFview] = useState<'by_irrigation' | 'by_state'>('by_irrigation')
  const dOpt = useMemo(() => drift.data && ({ grid: { left: 150, right: 30, top: 10, bottom: 28 }, tooltip: {}, xAxis: { type: 'value', name: 'PSI' }, yAxis: { type: 'category', inverse: true, data: drift.data.items.slice(0, 14).map((i: any) => i.feature) },
    series: [{ type: 'bar', data: drift.data.items.slice(0, 14).map((i: any) => ({ value: +i.psi.toFixed(3), itemStyle: { color: i.psi > 0.25 ? p.red : i.psi > 0.1 ? p.amber : p.green } })), markLine: { silent: true, symbol: 'none', data: [{ xAxis: 0.1 }, { xAxis: 0.25 }], lineStyle: { type: 'dashed', color: p.muted } } }] }), [drift.data])
  const fData = fair.data ? (fview === 'by_irrigation' ? fair.data.by_irrigation : fair.data.by_state.slice(0, 12)) : []
  const fKey = fview === 'by_irrigation' ? 'irrigation' : 'state'
  const fOpt = useMemo(() => fair.data && ({ grid: { left: 50, right: 14, top: 36, bottom: 70 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: fData.map((r: any) => r[fKey]), axisLabel: { rotate: 30, interval: 0 } }, yAxis: { type: 'value', max: 1, axisLabel: { formatter: (v: number) => `${v * 100}%` } },
    series: [{ name: 'recall', type: 'bar', data: fData.map((r: any) => +r.recall.toFixed(3)), itemStyle: { color: p.accent } }, { name: 'false-alarm rate', type: 'bar', data: fData.map((r: any) => +r.fpr.toFixed(3)), itemStyle: { color: p.amber } }, { name: 'actual failure rate', type: 'bar', data: fData.map((r: any) => +r.failure_rate.toFixed(3)), itemStyle: { color: p.muted + '99' } }] }), [fair.data, fview])
  return (
    <div className="space-y-6">
      <PageHeader step="H · Deployment" title="Deploy & Ethics" lead="How the model runs live, how we watch it, and how to use it fairly."
        why="A notebook is not a product. Live use needs limits, monitoring, a fairness check and clear rules." />
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <Stat label="Status" value={o ? 'Healthy' : '…'} tone="green" sub={o ? `up ${Math.floor(o.uptime_s / 60)} min` : ''} />
        <Stat label="Requests" value={o?.requests ?? '…'} sub={`${o?.errors ?? 0} errors`} />
        <Stat label="Latency p50 / p95" value={o ? `${o.p50_ms.toFixed(0)} / ${o.p95_ms.toFixed(0)} ms` : '…'} />
        <Stat label="Jobs running / queued" value={o?.jobs_active ?? '…'} sub={`limit ${o?.limits.concurrent_jobs} at once, ${o?.limits.job_seconds}s each`} />
        <Stat label="Model" value={o ? `v${o.model.version}` : '…'} sub={o ? `data ${o.model.data_hash}` : ''} />
      </div>
      <Card title="Architecture" sub="One container, free tier, stateless API"><Arch /></Card>
      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Scalability"><Layers className="text-accent" /><ul className="mt-2 list-disc space-y-1.5 pl-5 text-[14px] text-muted"><li><b className="text-ink">Predict is cheap:</b> one forest run, about 50–250 ms.</li><li><b className="text-ink">Training is queued:</b> 2 jobs at once, 90 s cap, 12 requests a minute per user, repeats cached.</li><li><b className="text-ink">Stateless API:</b> add more copies behind a load balancer. Move runs and feedback to Redis or Postgres.</li><li><b className="text-ink">Small data:</b> about 31 MB.</li></ul></Card>
        <Card title="Reliability"><Server className="text-accent" /><ul className="mt-2 list-disc space-y-1.5 pl-5 text-[14px] text-muted"><li><code>/health</code> check and a start-up self-test.</li><li>Bad inputs get a clear error, never a crash.</li><li>Versioned model and data hash. Tests run before every deploy.</li><li>A keep-warm ping stops cold starts on the free tier.</li></ul></Card>
        <Card title="Why this host"><Activity className="text-accent" /><p className="mt-2 text-[14px] text-muted">Hugging Face Spaces is free and has 16 GB RAM, enough to train XGBoost and run SHAP live. Small free hosts (~512 MB) would likely run out of memory. Static hosts cannot run scikit-learn.</p></Card>
      </div>
      <Card title="Data-drift monitor (PSI)" sub="2026 inputs vs training years. Under 0.1 stable · 0.1–0.25 shifted · over 0.25 big shift">
        {!drift.data ? <Skeleton h={300} /> : <><Chart option={dOpt} height={380} name="drift" /><Insight items={[`${drift.data.n_major} of ${drift.data.items.length} features show a major shift and ${drift.data.n_moderate} a moderate one in 2026. Shifts in weather features are expected (a different season); shifts in history features are expected too, since 2023–2025 yields are unpublished and the lags are filled differently. Any drift here lowers trust in the 2026 forecast until labels arrive.`]} /></>}
      </Card>
      <Card title="Fairness audit" sub="Does it work equally for all farmers? 2005–2022 predictions at Amber" right={<Seg value={fview} onChange={setFview} options={[{ v: 'by_irrigation', l: 'By irrigation' }, { v: 'by_state', l: 'By state' }]} />}>
        {!fair.data ? <Skeleton h={300} /> : <><Chart option={fOpt} height={340} name="fairness" /><Insight items={[`Recall differs by ${(fair.data.recall_gap_irrigation * 100).toFixed(0)} points between irrigation bands. Where recall is lower, more real failures are missed.`, `Failure rates in this audit: ${fair.data.by_irrigation.map((r: any) => `${r.irrigation} ${(r.failure_rate * 100).toFixed(0)}%`).join(', ')}. A missed warning costs a farmer more than a false alarm costs an officer, so the alert threshold can be tuned per use case (Predict → Decision controls).`]} /></>}
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Fair and safe use" right={<ShieldCheck className="text-accent" size={20} />}>
          <ul className="list-disc space-y-2 pl-5 text-[14.5px]">
            <li><b>Advice, not a verdict.</b> Never use it alone to refuse a claim, loan or relief. A person checks.</li>
            <li><b>Misses cost more than false alarms.</b> The default alert favours catching failures. The cost slider shows the trade-off.</li>
            <li><b>No personal data.</b> Your location is used in your browser only. Feedback saves district, year and outcome.</li>
            <li><b>Open reasons.</b> SHAP reasons, definitions, model card and data licences are all shown.</li>
            <li><b>Blind spots.</b> District averages hide small farms. Recent years (2016–2022) score lower than 2005–2015.</li>
          </ul></Card>
        <Card title="Model card" right={<Scale className="text-accent" size={20} />}>
          {o ? <div className="space-y-2 text-[14px]">
            <div className="flex justify-between"><span className="text-muted">Model</span><b className="text-right">{o.model.name}</b></div>
            <div className="flex justify-between"><span className="text-muted">Version / trained</span><b>{o.model.version} · {o.model.trained_at}</b></div>
            <div className="flex justify-between"><span className="text-muted">Intended use</span><b className="text-right">Early warning of district rice failure</b></div>
            <div className="flex justify-between"><span className="text-muted">Dev test 2005–2015</span><b className="num">ROC {fmt(o.model.metrics.dev_2005_2015['ROC-AUC'], 3)} · PR {fmt(o.model.metrics.dev_2005_2015['PR-AUC'], 3)}</b></div>
            <div className="flex justify-between"><span className="text-muted">Unseen 2016–2022</span><b className="num">ROC {fmt(o.model.metrics.holdout_2016_2022['ROC-AUC'], 3)} · PR {fmt(o.model.metrics.holdout_2016_2022['PR-AUC'], 3)}</b></div>
            <div className="flex justify-between"><span className="text-muted">Base rate (holdout)</span><b className="num">{pct(o.model.metrics.holdout_2016_2022.base_rate, 1)}</b></div>
            <div className="rounded-xl bg-tint p-3 text-[13px] text-muted"><b className="text-ink">Out of scope:</b> other crops, individual fields, price or market prediction, anything outside India’s kharif rice districts; do not use for claim denial.</div>
          </div> : <Skeleton h={200} />}
        </Card>
      </div>
      <Card title="Human-in-the-loop monitoring" sub="Farmer / officer outcome reports submitted on the Predict page">
        <div className="grid gap-3 sm:grid-cols-3"><Stat label="Reports received" value={fb.data?.reports ?? '…'} /><Stat label="Reported failures" value={fb.data?.failed ?? '…'} /><Stat label="Agree with 2026 forecast" value={fb.data?.agree_with_model ?? '…'} /></div>
        <Insight items={['Reports are saved on the server and reset when the free tier restarts. In real use they would be checked against each season’s forecast, and big gaps would trigger retraining.']} />
      </Card>
    </div>
  )
}

function Arch() {
  const B = ({ x, y, w, h, t, s, c = 'var(--accent-s)' }: any) => (
    <g><rect x={x} y={y} width={w} height={h} rx={12} fill={c} stroke="var(--rule)" /><text x={x + w / 2} y={y + h / 2 - (s ? 4 : -4)} textAnchor="middle" fontSize="13" fontWeight="700" fill="var(--ink)">{t}</text>{s && <text x={x + w / 2} y={y + h / 2 + 13} textAnchor="middle" fontSize="10.5" fill="var(--muted)">{s}</text>}</g>)
  const A = ({ x1, y1, x2, y2 }: any) => <g><line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--muted)" strokeWidth="1.6" markerEnd="url(#ar)" /></g>
  return (
    <svg viewBox="0 0 900 300" className="w-full" role="img" aria-label="Architecture diagram">
      <defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--muted)" /></marker></defs>
      <B x={10} y={110} w={130} h={64} t="Browser" s="React + ECharts" c="var(--gold-s)" /><A x1={140} y1={142} x2={200} y2={142} />
      <rect x={200} y={20} width={520} height={262} rx={16} fill="none" stroke="var(--accent)" strokeDasharray="6 5" /><text x={212} y={40} fontSize="11" fontWeight="700" fill="var(--accent)">ONE DOCKER IMAGE · Hugging Face Space (2 vCPU, 16 GB, free)</text>
      <B x={220} y={60} w={150} h={60} t="FastAPI" s="validation · rate limit" /><B x={220} y={190} w={150} h={64} t="Static React build" s="same origin, no CORS" />
      <A x1={295} y1={120} x2={295} y2={190} /><B x={410} y={50} w={140} h={58} t="Job queue" s="2 workers · 90 s cap" /><B x={410} y={130} w={140} h={58} t="scikit-learn · XGB" s="LightGBM · Optuna · SHAP" /><B x={410} y={210} w={140} h={58} t="Result cache" s="config hash → run" />
      <A x1={370} y1={90} x2={410} y2={80} /><A x1={480} y1={108} x2={480} y2={130} /><A x1={480} y1={188} x2={480} y2={210} />
      <B x={590} y={60} w={115} h={64} t="Champion" s="joblib · versioned" /><B x={590} y={170} w={115} h={80} t="Data" s="parquet + float16 weather ≈ 30 MB" />
      <A x1={550} y1={160} x2={590} y2={100} /><A x1={550} y1={160} x2={590} y2={200} />
      <B x={760} y={30} w={130} h={64} t="GitHub Actions" s="CI · daily IMD refresh" c="var(--tint)" /><B x={760} y={120} w={130} h={64} t="HF dataset repo" s="refreshed data · feedback" c="var(--tint)" /><B x={760} y={210} w={130} h={64} t="IMD / ICRISAT" s="source data" c="var(--tint)" />
      <A x1={825} y1={94} x2={825} y2={120} /><A x1={825} y1={210} x2={825} y2={184} /><A x1={760} y1={152} x2={705} y2={200} />
    </svg>
  )
}
