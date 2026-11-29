import { useMemo, useState } from 'react'
import { Card, PageHeader, Seg, Select, Skeleton, Insight, Field, Slider, Badge } from '../components/ui'
import Chart, { SERIES, palette } from '../components/Chart'
import RiskMap from '../components/RiskMap'
import { useApi } from '../lib/hooks'
import { useColumns } from '../lib/store'
import { fmt } from '../lib/api'

export default function Prepare() {
  const cols = useColumns()
  const [s, setS] = useState({ labelled_only: true, drop_sparse: true, sparse_threshold: 0.4, impute: 'median', winsorise: false, scale: 'none', variable: 'mid_rain' })
  const prep = useApi<any>('/api/prep/preview', s, [JSON.stringify(s)], 300)
  const p = palette()
  const hist = useMemo(() => prep.data && ({ grid: { left: 50, right: 16, top: 30, bottom: 36 }, legend: { top: 0 }, tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', data: prep.data.hist.edges.slice(0, -1).map((e: number) => e.toFixed(1)) }, yAxis: { type: 'value' },
    series: [{ name: 'before', type: 'bar', data: prep.data.hist.before, itemStyle: { color: p.muted + '88' } }, { name: 'after', type: 'bar', data: prep.data.hist.after, itemStyle: { color: p.accent + 'cc' } }] }), [prep.data])
  const set = (k: string, v: any) => setS({ ...s, [k]: v })
  return (
    <div className="space-y-6">
      <PageHeader step="D · Data preparation" title="Prepare" lead="Switch each cleaning step on or off. See what changes, and why."
        why="Raw data has gaps and mixed scales. Fix them using training years only, or the test data leaks." />
      <Card title="Cleaning pipeline" sub="Toggle steps; counts and the distribution update live">
        <div className="grid gap-4 md:grid-cols-3">
          <Field label="Keep rows with a label"><Seg value={s.labelled_only ? 'y' : 'n'} onChange={v => set('labelled_only', v === 'y')} options={[{ v: 'y', l: 'on' }, { v: 'n', l: 'off' }]} /></Field>
          <Field label="Drop sparse features"><Seg value={s.drop_sparse ? 'y' : 'n'} onChange={v => set('drop_sparse', v === 'y')} options={[{ v: 'y', l: 'on' }, { v: 'n', l: 'off' }]} /></Field>
          <Slider label="Sparse threshold (missing share)" value={s.sparse_threshold} onChange={v => set('sparse_threshold', v)} min={0.05} max={0.95} step={0.05} fmtv={v => `${(v * 100).toFixed(0)}%`} />
          <Field label="Imputation" hint="iterative = an ML model fills each gap"><Seg value={s.impute} onChange={v => set('impute', v)} options={['none', 'median', 'knn', 'iterative'].map(v => ({ v, l: v }))} /></Field>
          <Field label="Winsorise 1% / 99%"><Seg value={s.winsorise ? 'y' : 'n'} onChange={v => set('winsorise', v === 'y')} options={[{ v: 'y', l: 'on' }, { v: 'n', l: 'off' }]} /></Field>
          <Field label="Scaling"><Seg value={s.scale} onChange={v => set('scale', v)} options={['none', 'standard', 'robust'].map(v => ({ v, l: v }))} /></Field>
        </div>
        {prep.loading && !prep.data ? <div className="mt-4"><Skeleton h={220} /></div> : prep.data && (
          <div className="mt-5 grid gap-5 lg:grid-cols-2">
            <ol className="space-y-2.5">
              {prep.data.log.map((l: any, i: number) => (
                <li key={i} className="rounded-xl border border-rule p-3 text-[13.5px]">
                  <div className="flex flex-wrap items-center gap-2"><Badge>{i}</Badge><b>{l.step}</b>
                    <span className="num text-muted">{l.rows?.toLocaleString()} rows{l.features ? ` · ${l.features} features` : ''}{l.missing_cells !== undefined ? ` · ${l.missing_cells.toLocaleString()} missing cells` : ''}{l.values_capped !== undefined ? ` · ${l.values_capped} values capped` : ''}</span></div>
                  {l.dropped?.length > 0 && <div className="mt-1 text-[12px] text-muted">dropped: {l.dropped.join(', ')}</div>}
                  {l.masked_rmse_std_units !== undefined && <div className="mt-1 text-[12.5px]"><b>Imputation quality:</b> hiding 5% of known values and re-imputing gives RMSE = {fmt(l.masked_rmse_std_units, 2)} standard deviations (lower is better).</div>}
                  <div className="mt-1 text-[12.5px] text-muted">Why: {l.reason}</div>
                </li>))}
            </ol>
            <div>
              <Field label="Show spread of"><Select value={s.variable} onChange={v => set('variable', v)} options={(cols?.numeric ?? []).map((c: any) => ({ v: c.name, l: c.name }))} /></Field>
              <Chart option={hist} height={260} name="prep-hist" />
              <Insight items={[`${s.variable}: mean ${fmt(prep.data.summary_before.mean, 2)} → ${fmt(prep.data.summary_after.mean, 2)}, std ${fmt(prep.data.summary_before.std, 2)} → ${fmt(prep.data.summary_after.std, 2)}. Final: ${prep.data.final_rows.toLocaleString()} rows × ${prep.data.final_features} features.`]} />
            </div>
          </div>)}
      </Card>
      <PCA />
      <Clusters />
    </div>
  )
}

function PCA() {
  const groups = ['pre_stage', 'early_stage', 'mid_stage', 'spei', 'z_scores', 'history']
  const [sel, setSel] = useState(['pre_stage', 'early_stage', 'mid_stage'])
  const r = useApi<any>(sel.length ? '/api/prep/pca' : null, { groups: sel }, [sel.join()], 200)
  const p = palette(); const d = r.data
  const scree = d && { grid: { left: 50, right: 50, top: 30, bottom: 36 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: d.explained.map((_: number, i: number) => `PC${i + 1}`) },
    yAxis: [{ type: 'value', name: 'variance', axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}%` } }, { type: 'value', max: 1, axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}%` }, splitLine: { show: false } }],
    series: [{ name: 'explained', type: 'bar', data: d.explained, itemStyle: { color: p.accent } }, { name: 'cumulative', type: 'line', yAxisIndex: 1, data: d.cumulative, lineStyle: { color: p.gold, width: 3 }, symbol: 'circle' }] }
  const proj = d && { grid: { left: 46, right: 16, top: 24, bottom: 40 }, tooltip: {}, legend: { top: 0 }, xAxis: { type: 'value', name: 'PC1', scale: true }, yAxis: { type: 'value', name: 'PC2', scale: true },
    series: [0, 1].map(c => ({ name: c ? 'failure' : 'normal', type: 'scatter', symbolSize: 5, itemStyle: { color: c ? p.red : p.accent, opacity: c ? 0.6 : 0.3 }, data: d.points.x.map((x: number, i: number) => [x, d.points.y[i], d.points.color[i]]).filter((q: any) => q[2] === c) })) }
  return (
    <Card title="Dimensionality reduction — PCA" sub="Merges similar features into a few new ones, ordered by how much they explain.">
      <div className="mb-3 flex flex-wrap gap-2">{groups.map(g => <button key={g} onClick={() => setSel(sel.includes(g) ? sel.filter(x => x !== g) : [...sel, g])} className={`rounded-full border px-3 py-1 text-[13px] font-semibold ${sel.includes(g) ? 'border-accent bg-accent-s text-accent-d' : 'border-rule text-muted'}`}>{g}</button>)}</div>
      {r.error ? <p className="rounded-xl border border-rule p-4 text-[14px] text-muted">{r.error} Add another group.</p> : !sel.length ? <p className="rounded-xl border border-rule p-4 text-[14px] text-muted">Pick at least one group.</p> : !d ? <Skeleton h={260} /> : <><div className="grid gap-4 lg:grid-cols-2"><Chart option={scree} height={280} name="pca-scree" /><Chart option={proj} height={280} name="pca-projection" /></div>
        <div className="mt-3 grid gap-3 md:grid-cols-3">{Object.entries(d.loadings).map(([pc, l]: any) => <div key={pc} className="rounded-xl border border-rule p-3 text-[13px]"><b>{pc} top loadings</b>{l.map((x: any) => <div key={x.feature} className="flex justify-between"><span>{x.feature}</span><span className="num">{x.loading.toFixed(2)}</span></div>)}</div>)}</div>
        <Insight items={[`${d.n_features} features shrink to ${d.components_for_90pct} parts that hold 90% of the information. Many features say the same thing. Failed (red) and normal seasons overlap, so no simple straight cut separates them. That is why tree models are used.`]} /></>}
    </Card>
  )
}

function Clusters() {
  const [method, setMethod] = useState('kmeans'); const [k, setK] = useState(3); const [eps, setEps] = useState(1.0)
  const r = useApi<any>('/api/prep/cluster', { method, k, eps, min_samples: 5 }, [method, k, eps], 250)
  const p = palette(); const d = r.data
  const elbow = d && { grid: { left: 50, right: 50, top: 30, bottom: 36 }, legend: { top: 0 }, tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: d.elbow.map((e: any) => e.k) },
    yAxis: [{ type: 'value', name: 'inertia' }, { type: 'value', name: 'silhouette', splitLine: { show: false } }],
    series: [{ name: 'inertia (elbow)', type: 'line', data: d.elbow.map((e: any) => e.inertia), lineStyle: { color: p.accent, width: 3 } }, { name: 'K-means silhouette', type: 'line', yAxisIndex: 1, data: d.elbow.map((e: any) => e.silhouette), lineStyle: { color: p.gold, width: 3 } }, { name: 'Ward silhouette', type: 'line', yAxisIndex: 1, data: d.elbow.map((e: any) => e.ward_silhouette), lineStyle: { color: SERIES[2], type: 'dashed' } }] }
  const pts = d && { grid: { left: 40, right: 16, top: 24, bottom: 36 }, legend: { top: 0 }, tooltip: {}, xAxis: { type: 'value', scale: true }, yAxis: { type: 'value', scale: true },
    series: Array.from(new Set<number>(d.points.cluster)).sort().map(c => ({ name: c === -1 ? 'noise' : `zone ${c}`, type: 'scatter', symbolSize: 6, itemStyle: { color: c === -1 ? p.muted : SERIES[c % 7], opacity: 0.75 }, data: d.points.x.map((x: number, i: number) => [x, d.points.y[i]]).filter((_: any, i: number) => d.points.cluster[i] === c) })) }
  const vals = d ? Object.fromEntries(Object.entries(d.labels).map(([c, l]: any) => [c, { v: l }])) : {}
  const max = d ? Math.max(...(Object.values(d.labels) as number[])) : 2
  return (
    <Card title="Clustering — agro-climatic zones (labelling through clustering)" sub="Districts grouped by 1990–2004 climate. No yield is used, so the label cannot leak.">
      <div className="mb-3 grid gap-3 sm:grid-cols-3"><Field label="Algorithm"><Seg value={method} onChange={setMethod} options={[{ v: 'kmeans', l: 'K-means' }, { v: 'ward', l: 'Ward' }, { v: 'dbscan', l: 'DBSCAN' }]} /></Field>
        {method !== 'dbscan' ? <Slider label="Clusters k" value={k} onChange={setK} min={2} max={8} /> : <Slider label="eps (radius)" value={eps} onChange={setEps} min={0.4} max={3} step={0.1} />}</div>
      {!d ? <Skeleton h={300} /> : <><div className="grid gap-4 lg:grid-cols-3"><Chart option={elbow} height={290} name="elbow" /><Chart option={pts} height={290} name="clusters-pca" />
        <RiskMap values={vals} mode="continuous" range={[-1, Math.max(1, max)]} height={290} name="zones-map" /></div>
        <div className="mt-3 overflow-auto"><table className="t"><thead><tr><th>cluster</th>{Object.keys(d.profiles[0] ?? {}).filter(k => k !== 'cluster').map(k => <th key={k}>{k}</th>)}<th>districts</th></tr></thead><tbody>{d.profiles.map((r: any) => <tr key={r.cluster}><td className="font-semibold">{r.cluster === -1 ? 'noise' : `zone ${r.cluster}`}</td>{Object.entries(r).filter(([k]) => k !== 'cluster').map(([k, v]: any) => <td key={k} className="num">{v}</td>)}<td className="num">{d.sizes[r.cluster]}</td></tr>)}</tbody></table></div>
        <Insight items={[`${method} found ${d.k} group(s)${d.silhouette !== null ? `, silhouette ${d.silhouette.toFixed(2)}` : ''}${d.noise_points ? `, ${d.noise_points} odd districts left out` : ''}. Best K-means k = ${d.elbow.reduce((a: any, b: any) => (b.silhouette > a.silhouette ? b : a)).k}. The table shows what each zone looks like.`]} /></>}
    </Card>
  )
}
