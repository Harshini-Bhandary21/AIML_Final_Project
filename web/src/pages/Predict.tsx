import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { ShieldAlert, Wheat, Droplets, RotateCcw, AlertTriangle, CheckCircle2, Upload } from 'lucide-react'
import { Card, PageHeader, Seg, Select, Skeleton, Insight, Field, Slider, Btn, Badge, Stat, TextInput, DataTable } from '../components/ui'
import Chart, { palette } from '../components/Chart'
import RiskMap from '../components/RiskMap'
import Gauge from '../components/Gauge'
import { StageArt, stageLabel } from '../components/Art'
import DistrictPicker from '../components/DistrictPicker'
import { api, inr, notify, pct } from '../lib/api'
import { useApi } from '../lib/hooks'
import { useDistricts } from '../lib/store'

const TABS = [['crop', 'Check my crop'], ['national', 'National scenario'], ['decide', 'Decision controls'], ['batch', 'Batch & feedback']] as const
export default function Predict() {
  const [sp, setSp] = useSearchParams()
  const tab = sp.get('tab') ?? 'crop'
  const setTab = (k: string) => setSp(p => { p.set('tab', k); return p }, { replace: true })
  return (
    <div className="space-y-6">
      <PageHeader step="★ · Predict with your own inputs" title="Predict" lead="Enter your field. We rebuild the weather features and score the season. Then try what-if weather."
        why="You get a chance of failure, the reasons, what to do, and money at risk. It advises. A person decides." />
      <div className="flex flex-wrap gap-2">{TABS.map(([k, l]) => <button key={k} onClick={() => setTab(k)} className={`rounded-xl border px-3.5 py-1.5 text-[13.5px] font-semibold transition ${tab === k ? 'border-accent bg-accent text-white dark:text-[#06140e]' : 'border-rule bg-card hover:bg-tint'}`}>{l}</button>)}</div>
      {tab === 'crop' && <CheckCrop />}{tab === 'national' && <National />}{tab === 'decide' && <Decide />}{tab === 'batch' && <Batch />}
    </div>
  )
}

const L = {
  en: { risk: 'Risk this season', why: 'Why', todo: 'What you can do', loss: 'Money at risk', exp: 'expected loss', ifFail: 'if the season fails' },
  hi: { risk: 'इस मौसम का जोखिम', why: 'कारण', todo: 'आप क्या कर सकते हैं', loss: 'जोखिम में राशि', exp: 'अपेक्षित नुकसान', ifFail: 'फसल असफल होने पर' },
  mr: { risk: 'या हंगामाचा धोका', why: 'कारण', todo: 'तुम्ही काय करू शकता', loss: 'धोक्यातील रक्कम', exp: 'अपेक्षित नुकसान', ifFail: 'पीक अपयशी ठरल्यास' },
} as const

function CheckCrop() {
  const [sp, setSp] = useSearchParams()
  const [dist, setDist] = useState(+(sp.get('d') ?? 1)); const [year, setYear] = useState(2026)
  const [sow, setSow] = useState('2026-06-01'); const [dur, setDur] = useState('medium'); const [irr, setIrr] = useState('district')
  const [area, setArea] = useState(2); const [price, setPrice] = useState(2369); const [lang, setLang] = useState<'en' | 'hi' | 'mr'>('en')
  const [wi, setWi] = useState({ pre: 0, early: 0, mid: 0, late: 0, dT: 0, dry: -1, heat: -1 })
  const changed = wi.pre || wi.early || wi.mid || wi.late || wi.dT || wi.dry >= 0 || wi.heat >= 0
  useEffect(() => { setSow(`${year}-06-01`) }, [year])
  const body = { dist_code: dist, year, sowing_date: sow, duration: dur, irrigation: irr, area_ha: area, price_quintal: price, lang,
    what_if: changed ? { rain_pct: { pre: wi.pre, early: wi.early, mid: wi.mid, late: wi.late }, d_t: wi.dT, dry_spell_mid: wi.dry >= 0 ? wi.dry : null, heat_days_mid: wi.heat >= 0 ? wi.heat : null } : null }
  const res = useApi<any>('/api/predict', body, [JSON.stringify(body)], 250)
  const map = useApi<any>(`/api/map/risk?year=${year}`, undefined, [year])
  const mv = map.data ? Object.fromEntries(map.data.items.map((i: any) => [i.dist_code, { v: i.p }])) : {}
  const d = res.data; const t = L[lang]; const p = palette()
  const resultRef = useRef<HTMLDivElement>(null)
  const pick = (c: number) => { setDist(c); setSp(p => { p.set('d', String(c)); return p }, { replace: true }) }
  const pickOnMap = (c: number) => { pick(c); setTimeout(() => resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 80) }

  const shap = useMemo(() => d && ({ grid: { left: 180, right: 24, top: 10, bottom: 24 }, tooltip: {}, xAxis: { type: 'value' }, yAxis: { type: 'category', inverse: true, data: d.explanation.items.map((i: any) => i.feature) },
    series: [{ type: 'bar', data: d.explanation.items.map((i: any) => ({ value: +i.contribution.toFixed(4), itemStyle: { color: i.contribution > 0 ? p.red : p.green } })) }] }), [d])
  const wx = useMemo(() => d && ({ grid: { left: 50, right: 14, top: 34, bottom: 30 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: ['Pre (nursery)', 'Early (tillering)', 'Mid (flowering)', 'Late (grain fill)'] }, yAxis: { type: 'value', name: 'rain mm' },
    series: [{ name: 'this season', type: 'bar', data: ['pre', 'early', 'mid', 'late'].map(s => d.weather.stages[s].rain), itemStyle: { color: p.accent } }, { name: 'normal (1990–2004)', type: 'bar', data: ['pre', 'early', 'mid', 'late'].map(s => d.weather.normal_stage_rain[s]), itemStyle: { color: p.muted + '88' } }] }), [d])
  const hist = useMemo(() => d && ({ grid: { left: 46, right: 10, top: 20, bottom: 26 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: d.history.recent.map((r: any) => r.year) }, yAxis: { type: 'value', name: 'yield vs normal %' },
    series: [{ type: 'bar', data: d.history.recent.map((r: any) => ({ value: r.anomaly_pct, itemStyle: { color: r.failure ? p.red : p.accent } })) }, { type: 'line', markLine: { silent: true, symbol: 'none', lineStyle: { color: p.gold, type: 'dashed' }, data: [{ yAxis: -20 }], label: { formatter: 'failure line (−20%)' } }, data: [] }] }), [d])

  return (
    <div className="grid gap-5 xl:grid-cols-[350px_minmax(0,1fr)]">
      <div className="space-y-5">
        <Card title="Your field">
          <div className="space-y-3.5">
            <Field label="District"><DistrictPicker value={dist} onChange={pick} /></Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Season"><Select value={String(year)} onChange={v => setYear(+v)} options={Array.from({ length: 31 }, (_, i) => 2026 - i).map(y => ({ v: String(y), l: y === 2026 ? '2026 (forecast)' : String(y) }))} /></Field>
              <Field label="Nursery sowing date"><TextInput type="date" value={sow} min={`${year}-05-15`} max={`${year}-07-20`} onChange={e => setSow(e.target.value)} /></Field>
            </div>
            <Field label="Variety duration" hint="short ~110 · medium ~130 · long ~150 days"><Seg value={dur} onChange={setDur} options={[{ v: 'short', l: 'Short' }, { v: 'medium', l: 'Medium' }, { v: 'long', l: 'Long' }]} /></Field>
            <Field label="Irrigation"><Seg value={irr} onChange={setIrr} options={[{ v: 'district', l: 'District' }, { v: 'rainfed', l: 'Rainfed' }, { v: 'partial', l: 'Partial' }, { v: 'irrigated', l: 'Irrigated' }]} /></Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Area (hectares)"><TextInput type="number" min={0.1} max={10000} step={0.5} value={area} onChange={e => setArea(Math.max(0.1, +e.target.value))} /></Field>
              <Field label="Price ₹/quintal" hint="2025-26 MSP default; edit"><TextInput type="number" min={500} max={10000} value={price} onChange={e => setPrice(+e.target.value)} /></Field>
            </div>
            <Field label="Language"><Seg value={lang} onChange={setLang} options={[{ v: 'en', l: 'English' }, { v: 'hi', l: 'हिंदी' }, { v: 'mr', l: 'मराठी' }]} /></Field>
          </div>
        </Card>
        <Card title="What-if weather" sub="Change the weather. Watch the risk move." right={<Btn kind="ghost" small onClick={() => setWi({ pre: 0, early: 0, mid: 0, late: 0, dT: 0, dry: -1, heat: -1 })}><RotateCcw size={13} /> Reset</Btn>}>
          <div className="space-y-3">
            {(['pre', 'early', 'mid', 'late'] as const).map(s => <Slider key={s} label={`Rain · ${s} stage`} value={wi[s]} onChange={v => setWi({ ...wi, [s]: v })} min={-80} max={80} step={5} unit="%" fmtv={v => (v > 0 ? `+${v}` : `${v}`)} />)}
            <Slider label="Warming (all stages)" value={wi.dT} onChange={v => setWi({ ...wi, dT: v })} min={-2} max={4} step={0.5} unit=" °C" fmtv={v => (v > 0 ? `+${v}` : `${v}`)} />
            <Slider label="Longest dry spell at flowering" value={wi.dry} onChange={v => setWi({ ...wi, dry: v })} min={-1} max={40} fmtv={v => (v < 0 ? 'as observed' : `${v} days`)} />
            <Slider label="Heat days (≥35 °C) at flowering" value={wi.heat} onChange={v => setWi({ ...wi, heat: v })} min={-1} max={40} fmtv={v => (v < 0 ? 'as observed' : `${v} days`)} />
          </div>
        </Card>
      </div>
      <div className="space-y-5" ref={resultRef}>
        {res.error ? <div className="rounded-xl border border-risk-red p-4">{res.error}</div> : !d ? <Skeleton h={360} /> : (
          <Card className={res.loading ? 'opacity-70 transition' : 'transition'}>
            <div className="grid gap-5 md:grid-cols-[290px_1fr]">
              <div className="flex flex-col items-center text-center">
                <div className="text-[12px] font-bold uppercase tracking-wide text-muted">{d.district.name}, {d.district.state} · {d.year}</div>
                <Gauge p={d.p_failure} label="chance of crop failure" />
                <Badge risk={d.risk}>{d.risk_label}</Badge>
                {d.baseline && <div className="mt-2 text-[13px] text-muted">Observed-weather baseline: <b className="num text-ink">{pct(d.baseline.p_failure)}</b> ({d.baseline.risk}){d.p_failure !== d.baseline.p_failure && <span className={d.p_failure > d.baseline.p_failure ? 'text-risk-red' : 'text-risk-green'}> · {d.p_failure > d.baseline.p_failure ? '▲' : '▼'} {Math.abs((d.p_failure - d.baseline.p_failure) * 100).toFixed(0)} pts</span>}</div>}
                <div className="mt-1 text-[11.5px] text-muted">answered in {d.ms} ms</div>
              </div>
              <div className="space-y-4">
                {d.expected_loss_rupees !== undefined && (
                  <div className="rounded-xl border border-gold bg-gold-s p-4"><div className="flex items-center gap-2 text-[13px] font-bold uppercase tracking-wide text-[#8a5f06] dark:text-gold"><Wheat size={16} /> {t.loss} · {d.area_ha} ha</div>
                    <div className="mt-1 flex flex-wrap items-baseline gap-x-6 gap-y-1"><div><span className="display num text-3xl font-extrabold">{inr(d.expected_loss_rupees)}</span> <span className="text-[13px] text-muted">{t.exp}</span></div><div><span className="display num text-xl font-bold">{inr(d.loss_if_fail_rupees)}</span> <span className="text-[13px] text-muted">{t.ifFail} (≈ −{d.expected_drop_if_fail_pct.toFixed(0)}% of {Math.round(d.normal_yield_kgha).toLocaleString()} kg/ha)</span></div></div>
                    <div className="mt-1 text-[12px] text-muted">expected loss = P(failure) × typical drop × normal yield × area × price</div></div>)}
                <div><h3 className="mb-1.5 flex items-center gap-2 text-[15px] font-bold"><ShieldAlert size={16} className="text-risk-red" /> {t.why}</h3>
                  {d.reasons.length ? <ul className="space-y-1.5">{d.reasons.map((r: any, i: number) => <li key={i} className="rounded-lg bg-tint px-3 py-1.5 text-[14px]">{r.text}</li>)}</ul> : <p className="text-[14px] text-muted">No single strong stress signal — risk comes from many small factors (see the chart below).</p>}</div>
                <div><h3 className="mb-1.5 flex items-center gap-2 text-[15px] font-bold"><Droplets size={16} className="text-accent" /> {t.todo}</h3><ul className="space-y-1.5">{d.actions.map((a: string, i: number) => <li key={i} className="flex gap-2 text-[14px]"><CheckCircle2 size={16} className="mt-0.5 shrink-0 text-accent" />{a}</li>)}</ul></div>
              </div>
            </div>
            {d.note && <div className="mt-4 flex gap-2 rounded-xl border border-risk-amber bg-amber-s p-3 text-[13px]"><AlertTriangle size={16} className="mt-0.5 shrink-0 text-risk-amber" />{d.note}</div>}
          </Card>)}
        <div className="grid gap-5 lg:grid-cols-2">
          <Card title="Pick on the map" sub={map.data?.source}><RiskMap values={mv} onPick={pickOnMap} selected={dist} height={380} name={`map-${year}`} /></Card>
          <Card title="Why the model says this" sub="Red raises the risk. Green lowers it.">{d ? <Chart option={shap} height={380} name="shap-district" /> : <Skeleton h={380} />}</Card>
        </div>
        {d && <div className="grid gap-5 lg:grid-cols-2">
          <Card title="Rain by growth stage vs normal"><div className="mb-2 grid grid-cols-2 gap-2 sm:grid-cols-4">{(['pre', 'early', 'mid', 'late'] as const).map(k => <div key={k} className="flex items-center gap-2 rounded-xl bg-tint p-1.5"><StageArt stage={k} size={34} /><span className="text-[11.5px] font-semibold leading-tight">{stageLabel(k)}</span></div>)}</div><Chart option={wx} height={260} name="stage-rain" />
            <Insight items={[`Flowering stage: ${d.weather.stages.mid.rain?.toFixed(0)} mm rain (normal ${d.weather.normal_stage_rain.mid.toFixed(0)}), longest dry spell ${d.weather.stages.mid.dry_spell?.toFixed(0)} days (normal ${d.weather.normal_stage_dry_spell.mid.toFixed(0)}), ${d.weather.stages.mid.heat_days?.toFixed(0)} hot days (normal ${d.weather.normal_stage_heat_days.mid.toFixed(0)}).`]} /></Card>
          <Card title="Past seasons here" sub={`${d.history.failures} failures in ${d.history.seasons} labelled seasons`}><Chart option={hist} height={260} name="district-history" /></Card></div>}
      </div>
    </div>
  )
}

function National() {
  const [year, setYear] = useState(2026); const [rain, setRain] = useState(-20); const [dT, setDT] = useState(1)
  const r = useApi<any>('/api/scenario/national', { year, rain_pct: rain, d_t: dT }, [year, rain, dT], 250)
  const d = r.data
  const before = d ? Object.fromEntries(d.items.map((i: any) => [i.dist_code, { v: i.p0 }])) : {}
  const after = d ? Object.fromEntries(d.items.map((i: any) => [i.dist_code, { v: i.p1 }])) : {}
  const cnt = (c: any) => <div className="flex gap-2 text-[13px] font-semibold"><span className="rounded-full bg-risk-red px-2.5 py-0.5 text-white">{c.Red} Red</span><span className="rounded-full bg-risk-amber px-2.5 py-0.5 text-[#241904]">{c.Amber} Amber</span><span className="rounded-full bg-risk-green px-2.5 py-0.5 text-white">{c.Green} Green</span></div>
  return (
    <div className="space-y-5">
      <Card title="National climate scenario" sub="Shift rain and heat for every district. See who turns Red.">
        <div className="grid gap-4 md:grid-cols-3"><Field label="Season"><Select value={String(year)} onChange={v => setYear(+v)} options={Array.from({ length: 31 }, (_, i) => 2026 - i).map(y => ({ v: String(y), l: String(y) }))} /></Field>
          <Slider label="Monsoon rain" value={rain} onChange={setRain} min={-50} max={50} step={5} unit="%" fmtv={v => (v > 0 ? `+${v}` : `${v}`)} /><Slider label="Warming" value={dT} onChange={setDT} min={-1} max={4} step={0.5} unit=" °C" fmtv={v => (v > 0 ? `+${v}` : `${v}`)} /></div>
      </Card>
      {!d ? <Skeleton h={420} /> : <>
        <div className="grid gap-3 sm:grid-cols-4"><Stat label="Red districts" value={`${d.baseline_counts.Red} → ${d.scenario_counts.Red}`} tone="red" /><Stat label="Newly Red" value={d.moved_to_red} sub="were not Red at baseline" /><Stat label="Mean P(failure)" value={`${pct(d.mean_p_baseline, 1)} → ${pct(d.mean_p_scenario, 1)}`} /><Stat label="Scenario" value={`${rain > 0 ? '+' : ''}${rain}% · ${dT > 0 ? '+' : ''}${dT}°C`} /></div>
        <div className="grid gap-5 lg:grid-cols-2"><Card title="Baseline" right={cnt(d.baseline_counts)}><RiskMap values={before} height={420} name="national-baseline" /></Card><Card title="Scenario" right={cnt(d.scenario_counts)}><RiskMap values={after} height={420} name="national-scenario" /></Card></div>
        <Insight items={[`${rain}% rain and ${dT > 0 ? '+' : ''}${dT} °C moves ${d.moved_to_red} more districts to Red. Average failure chance goes from ${pct(d.mean_p_baseline, 1)} to ${pct(d.mean_p_scenario, 1)}.`, d.note]} /></>}
    </div>
  )
}

function Decide() {
  const [mode, setMode] = useState<'cost' | 'budget'>('cost'); const [cost, setCost] = useState(5); const [budget, setBudget] = useState(60)
  const r = useApi<any>('/api/threshold/optimise', { run: 'champion', mode, cost_ratio: cost, budget }, [mode, cost, budget], 200)
  const ds = useDistricts(); const top = useApi<any>('/api/map/risk?year=2026', undefined, [])
  const d = r.data; const p = palette()
  const name = useMemo(() => Object.fromEntries((ds?.items ?? []).map((i: any) => [i.dist_code, `${i.district}, ${i.state}`])), [ds])
  const curve = d?.curve && ({ grid: { left: 54, right: 50, top: 30, bottom: 34 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: d.curve.map((c: any) => c.threshold.toFixed(2)), name: 'threshold' },
    yAxis: [{ type: 'value', name: 'cost' }, { type: 'value', name: 'recall', max: 1, splitLine: { show: false } }], series: [{ name: 'expected cost', type: 'line', data: d.curve.map((c: any) => c.cost), lineStyle: { color: p.accent, width: 3 } }, { name: 'recall', type: 'line', yAxisIndex: 1, data: d.curve.map((c: any) => +c.recall.toFixed(3)), lineStyle: { color: p.red, width: 3 } }] })
  const ranked = (top.data?.items ?? []).filter((i: any) => i.p != null).sort((a: any, b: any) => b.p - a.p).slice(0, budget)
  return (
    <div className="space-y-5">
      <Card title="Decision controls" sub="Turn model numbers into a decision">
        <div className="grid gap-4 md:grid-cols-3"><Field label="Mode"><Seg value={mode} onChange={setMode} options={[{ v: 'cost', l: 'Cost of a miss' }, { v: 'budget', l: 'Visit budget' }]} /></Field>
          {mode === 'cost' ? <Slider label="A missed failure costs … × a false alarm" value={cost} onChange={setCost} min={1} max={30} unit="×" /> : <Slider label="Districts we can visit" value={budget} onChange={setBudget} min={10} max={200} step={5} />}</div>
      </Card>
      {!d ? <Skeleton h={320} /> : mode === 'cost' ? <div className="grid gap-5 lg:grid-cols-[1fr_340px]"><Card title="Expected cost by alert threshold" sub="Backtest 2005–2022, unseen-year predictions"><Chart option={curve} height={300} name="cost-curve" /><Insight items={[d.reading]} /></Card>
        <Card title="Chosen operating point"><div className="space-y-1 text-[14px]"><div className="flex justify-between"><span>Alert at P ≥</span><b className="num">{d.best.threshold.toFixed(2)}</b></div><div className="flex justify-between"><span>Recall</span><b className="num">{pct(d.best.recall)}</b></div><div className="flex justify-between"><span>Precision</span><b className="num">{pct(d.best.precision)}</b></div><div className="flex justify-between"><span>Districts flagged</span><b className="num">{pct(d.best.flagged_share)}</b></div><div className="flex justify-between"><span>Missed / false alarms</span><b className="num">{d.best.fn} / {d.best.fp}</b></div></div></Card></div>
        : <div className="grid gap-5 lg:grid-cols-2"><Card title="If you had visited the top-N every year"><DataTable rows={d.by_year.map((x: any) => ({ year: x.year, visited: x.visited, 'real failures': x.failures, caught: x.caught, recall: x.recall, precision: x.precision }))} /><Insight items={[d.reading]} /></Card>
          <Card title={`2026: top ${budget} districts to visit`} sub="Highest forecast failure probability"><DataTable rows={ranked.map((x: any, i: number) => ({ rank: i + 1, district: name[x.dist_code], 'P(failure)': x.p, risk: x.risk }))} cols={[{ k: 'rank' }, { k: 'district' }, { k: 'P(failure)', f: (v: number) => pct(v) }, { k: 'risk', f: (v: string) => <Badge risk={v}>{v}</Badge> }]} /></Card></div>}
    </div>
  )
}

function Batch() {
  const [dist, setDist] = useState(1); const [outcome, setOutcome] = useState('failed'); const [fy, setFy] = useState(2026); const [comment, setComment] = useState('')
  const stats = useApi<any>('/api/feedback/stats', undefined, [])
  const [st, setSt] = useState<any>(null); const file = useRef<HTMLInputElement>(null); const [busy, setBusy] = useState(false)
  const up = async (f: File) => {
    setBusy(true)
    try { const fd = new FormData(); fd.append('file', f); const r = await fetch('/api/predict/batch', { method: 'POST', body: fd }); if (!r.ok) throw new Error((await r.json()).detail); const b = await r.blob(); const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = 'scored.csv'; a.click(); notify('Scored CSV downloaded') }
    catch (e: any) { notify(e.message, 'error') } finally { setBusy(false) }
  }
  const send = async () => { const r = await api('/api/feedback', { dist_code: dist, year: fy, outcome, comment: comment || null }); setSt(r); notify('Thank you — outcome recorded (no personal data stored)') }
  const s = st ?? stats.data
  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card title="Batch scoring" sub="Upload a CSV with dist_code, year (optional rain_pct, d_t). Max 5 MB, 500 rows.">
        <input ref={file} type="file" accept=".csv" hidden onChange={e => e.target.files?.[0] && up(e.target.files[0])} />
        <div className="flex flex-wrap gap-2"><Btn onClick={() => file.current?.click()} disabled={busy}><Upload size={15} /> {busy ? 'Scoring…' : 'Upload CSV'}</Btn>
          <a download="template.csv" href={`data:text/csv;charset=utf-8,dist_code,year,rain_pct,d_t%0A1,2026,0,0%0A2,2026,-20,1`}><Btn kind="ghost">Download template</Btn></a></div>
        <p className="mt-3 text-[13px] text-muted">District codes are in the Dataset page table (<code>dist_code</code>).</p>
      </Card>
      <Card title="Report what actually happened" sub="Only district, year and outcome are saved. No personal data.">
        <div className="space-y-3"><Field label="District"><DistrictPicker value={dist} onChange={setDist} /></Field>
          <div className="grid grid-cols-2 gap-3"><Field label="Season"><TextInput type="number" min={2020} max={2030} value={fy} onChange={e => setFy(+e.target.value)} /></Field><Field label="Outcome"><Seg value={outcome} onChange={setOutcome} options={[{ v: 'failed', l: 'Crop failed' }, { v: 'normal', l: 'Normal' }]} /></Field></div>
          <Field label="Comment (optional)"><TextInput maxLength={200} value={comment} onChange={e => setComment(e.target.value)} /></Field>
          <Btn onClick={send}>Submit</Btn>
          {s && <Insight items={[`${s.reports} report(s), ${s.failed} failures.${s.reports ? ` ${s.agree_with_model} match the 2026 forecast.` : ''}`]} />}</div>
      </Card>
    </div>
  )
}
