import { useState } from 'react'
import { ExternalLink } from 'lucide-react'
import { Card, PageHeader, DataTable, Skeleton, Select, TextInput, Field, Btn, Badge, Insight } from '../components/ui'
import { useApi } from '../lib/hooks'
import { useColumns } from '../lib/store'
import DataInUse from '../components/DataInUse'

export default function Dataset() {
  const dict = useApi<any>('/api/data/dictionary', undefined, [])
  const cols = useColumns()
  const [q, setQ] = useState('')
  const [role, setRole] = useState('all')
  const [f, setF] = useState({ state: '', district: '', year_min: 1990, year_max: 2026, failure: 'any', page: 0 })
  const rows = useApi<any>('/api/data/rows', { ...f, state: f.state || null, district: f.district || null, size: 12 }, [JSON.stringify(f)], 200)
  const items = (dict.data?.items ?? []).filter((i: any) => (role === 'all' || i.role === role) && (i.name + i.description).toLowerCase().includes(q.toLowerCase()))
  const roles = ['all', ...Array.from(new Set((dict.data?.items ?? []).map((i: any) => i.role)))] as string[]
  return (
    <div className="space-y-6">
      <PageHeader step="A · Data collection" title="Dataset" lead="Real data: district rice yields plus daily weather. Nothing is made up."
        why="Four public sources, joined by district and year. Every column is explained below." />
      <div className="grid gap-4 md:grid-cols-2">
        {dict.data?.sources.map((s: any) => (
          <Card key={s.name}><div className="flex items-start justify-between gap-2"><div><h3 className="font-bold">{s.name}</h3><p className="mt-1 text-[14px] text-muted">{s.what}</p></div>
            <a href={s.link} target="_blank" rel="noreferrer" className="text-accent" aria-label="open source"><ExternalLink size={16} /></a></div><div className="mt-2"><Badge>{s.licence}</Badge></div></Card>
        )) ?? <Skeleton h={140} />}
      </div>
      <DataInUse />
      <Card title="How the label is defined" sub="The target variable the whole project predicts">
        {dict.data ? <div className="space-y-2 text-[14.5px]"><p>{dict.data.label.definition}</p><p className="rounded-xl bg-tint p-3"><b>Worked example.</b> {dict.data.label.example}</p>
          <div className="grid gap-2 sm:grid-cols-4">{Object.entries(dict.data.label.stages).map(([k, v]) => <div key={k} className="rounded-xl border border-rule p-3 text-[13px]"><b className="capitalize">{k} stage</b><br /><span className="text-muted">{v as string}</span></div>)}</div></div> : <Skeleton />}
      </Card>
      <Card title={`Attribute dictionary (${items.length} of ${dict.data?.items.length ?? '…'} columns)`} sub="Live: type, unit, range, missing %, and whether the model uses it"
        right={<div className="flex flex-wrap gap-2"><TextInput placeholder="Search…" value={q} onChange={e => setQ(e.target.value)} className="!w-40" /><Select value={role} onChange={setRole} options={roles.map(r => ({ v: r, l: r }))} className="!w-40" /></div>}>
        {dict.loading && !dict.data ? <Skeleton h={300} /> : <DataTable rows={items} cols={[{ k: 'name', l: 'Attribute' }, { k: 'description', l: 'Description', f: (v: string) => <span className="whitespace-normal">{v}</span> }, { k: 'unit', l: 'Unit' }, { k: 'role', l: 'Role' }, { k: 'dtype', l: 'Type' }, { k: 'min' }, { k: 'max' }, { k: 'mean' }, { k: 'missing_pct', l: 'Missing %' }, { k: 'unique', l: 'Unique' }, { k: 'used_by_champion', l: 'In model', f: (v: boolean) => (v ? '✓' : '') }]} max={200} />}
        <Insight items={dict.data ? [`${dict.data.items.length} columns: stage weather, drought indices (SPEI), district history, irrigation, state and neighbour context. Late-season columns are for comparison only. They are not known in time.`] : null} />
      </Card>
      <Card title="Explore the rows" sub="Server-side filtering, sorting and paging" right={<a href={`/api/data/bi_export`}><Btn kind="ghost" small>Download BI export (CSV)</Btn></a>}>
        <div className="mb-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <Field label="State"><Select value={f.state} onChange={v => setF({ ...f, state: v, page: 0 })} options={[{ v: '', l: 'All states' }, ...(cols?.states ?? []).map((s: string) => ({ v: s, l: s }))]} /></Field>
          <Field label="District contains"><TextInput value={f.district} onChange={e => setF({ ...f, district: e.target.value, page: 0 })} /></Field>
          <Field label="From year"><TextInput type="number" value={f.year_min} onChange={e => setF({ ...f, year_min: +e.target.value, page: 0 })} /></Field>
          <Field label="To year"><TextInput type="number" value={f.year_max} onChange={e => setF({ ...f, year_max: +e.target.value, page: 0 })} /></Field>
          <Field label="Outcome"><Select value={f.failure} onChange={v => setF({ ...f, failure: v, page: 0 })} options={[{ v: 'any', l: 'Any' }, { v: '1', l: 'Failure only' }, { v: '0', l: 'Normal only' }]} /></Field>
        </div>
        {rows.data ? <><DataTable rows={rows.data.rows} /><div className="mt-3 flex items-center justify-between text-[13px] text-muted"><span>{rows.data.total.toLocaleString()} rows · rows after 2022 have no yield label yet (forecast years)</span>
          <span className="flex gap-2"><Btn kind="ghost" small disabled={f.page === 0} onClick={() => setF({ ...f, page: f.page - 1 })}>Prev</Btn><Btn kind="ghost" small disabled={(f.page + 1) * 12 >= rows.data.total} onClick={() => setF({ ...f, page: f.page + 1 })}>Next</Btn></span></div></> : <Skeleton h={260} />}
      </Card>
    </div>
  )
}
