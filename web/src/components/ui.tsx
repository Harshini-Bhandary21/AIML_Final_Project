import { ReactNode, createContext, useContext, useEffect, useMemo, useState } from 'react'
import { Info, Download, ChevronDown } from 'lucide-react'
import { setToast } from '../lib/api'

export const cx = (...a: (string | false | undefined | null)[]) => a.filter(Boolean).join(' ')

export function Card({ title, sub, right, children, className = '', pad = true }: { title?: ReactNode; sub?: ReactNode; right?: ReactNode; children: ReactNode; className?: string; pad?: boolean }) {
  return (
    <section className={cx('reveal rounded-card border border-rule bg-card shadow-card', className)}>
      {(title || right) && (
        <header className="flex items-start justify-between gap-3 px-5 pt-4">
          <div><h3 className="text-[17px] font-bold">{title}</h3>{sub && <p className="mt-0.5 text-[13px] text-muted">{sub}</p>}</div>
          {right}
        </header>
      )}
      <div className={pad ? 'p-5' : ''}>{children}</div>
    </section>
  )
}

export function PageHeader({ step, title, lead, why }: { step?: string; title: string; lead: ReactNode; why?: ReactNode }) {
  return (
    <div className="mb-6">
      {step && <span className="mb-2 inline-flex items-center rounded-full bg-accent-s px-2.5 py-0.5 text-xs font-bold tracking-wide text-accent-d">{step}</span>}
      <h1 className="display text-3xl font-extrabold sm:text-4xl">{title}</h1>
      <p className="mt-2 max-w-3xl text-[16px] text-muted">{lead}</p>
      {why && <Why>{why}</Why>}
    </div>
  )
}

export function Why({ children }: { children: ReactNode }) {
  const [o, setO] = useState(false)
  return (
    <div className="mt-3 max-w-3xl rounded-xl border border-rule bg-tint">
      <button onClick={() => setO(!o)} className="flex w-full items-center gap-2 px-3.5 py-2 text-left text-[13px] font-semibold text-accent-d" aria-expanded={o}>
        <Info size={15} /> Why this step? <ChevronDown size={15} className={cx('ml-auto transition', o && 'rotate-180')} />
      </button>
      {o && <div className="px-3.5 pb-3 text-[14px] text-muted">{children}</div>}
    </div>
  )
}

/** Auto-generated inference lines shown under every chart / table. */
export function Insight({ items, className = '' }: { items?: string[] | null; className?: string }) {
  if (!items || !items.length) return null
  return (
    <ul className={cx('mt-3 space-y-1.5 rounded-xl border-l-4 border-gold bg-gold-s px-4 py-3 text-[14px]', className)}>
      {items.map((t, i) => <li key={i}>{t}</li>)}
    </ul>
  )
}

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: 'red' | 'amber' | 'green' }) {
  const c = tone === 'red' ? 'text-risk-red' : tone === 'amber' ? 'text-risk-amber' : tone === 'green' ? 'text-risk-green' : 'text-ink'
  return (
    <div className="reveal lift rounded-xl border border-rule bg-card p-4">
      <div className="text-[12px] font-semibold uppercase tracking-wide text-muted">{label}</div>
      <div className={cx('display num mt-1 text-[28px] font-extrabold', c)}>{value}</div>
      {sub && <div className="mt-0.5 text-[12.5px] text-muted">{sub}</div>}
    </div>
  )
}

export function Seg<T extends string | number>({ value, onChange, options, label }: { value: T; onChange: (v: T) => void; options: { v: T; l: string }[]; label?: string }) {
  return (
    <div role="group" aria-label={label} className="inline-flex flex-wrap rounded-xl border border-rule bg-tint p-0.5">
      {options.map(o => (
        <button key={String(o.v)} onClick={() => onChange(o.v)} aria-pressed={o.v === value}
          className={cx('rounded-[10px] px-3 py-1.5 text-[13px] font-semibold transition', o.v === value ? 'bg-accent text-white shadow-sm dark:text-[#06140e]' : 'text-muted hover:text-ink')}>{o.l}</button>
      ))}
    </div>
  )
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-[12.5px] font-semibold text-muted">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-[12px] text-muted">{hint}</span>}
    </label>
  )
}

const inputCls = 'w-full rounded-xl border border-rule bg-card px-3 py-2 text-[14.5px] text-ink outline-none transition focus:border-accent'
export function Select({ value, onChange, options, className = '' }: { value: string; onChange: (v: string) => void; options: { v: string; l: string }[]; className?: string }) {
  return <select value={value} onChange={e => onChange(e.target.value)} className={cx(inputCls, className)}>{options.map(o => <option key={o.v} value={o.v}>{o.l}</option>)}</select>
}
export function TextInput(p: React.InputHTMLAttributes<HTMLInputElement>) { return <input {...p} className={cx(inputCls, p.className)} /> }

export function Slider({ label, value, onChange, min, max, step = 1, unit = '', fmtv }: { label: string; value: number; onChange: (v: number) => void; min: number; max: number; step?: number; unit?: string; fmtv?: (v: number) => string }) {
  return (
    <label className="block">
      <span className="mb-1 flex items-center justify-between text-[12.5px] font-semibold text-muted"><span>{label}</span><span className="num text-ink">{fmtv ? fmtv(value) : value}{unit}</span></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={e => onChange(+e.target.value)} className="w-full" />
    </label>
  )
}

export function Btn({ children, onClick, kind = 'primary', disabled, small, type = 'button' }: { children: ReactNode; onClick?: () => void; kind?: 'primary' | 'ghost' | 'gold'; disabled?: boolean; small?: boolean; type?: 'button' | 'submit' }) {
  const k = kind === 'primary' ? 'bg-accent text-white hover:bg-accent-d dark:text-[#06140e]' : kind === 'gold' ? 'bg-gold text-[#241904] hover:opacity-90' : 'border border-rule bg-card text-ink hover:bg-tint'
  return <button type={type} disabled={disabled} onClick={onClick} className={cx('inline-flex items-center justify-center gap-2 rounded-xl font-semibold transition disabled:opacity-50', small ? 'px-3 py-1.5 text-[13px]' : 'px-4 py-2.5 text-[14.5px]', k)}>{children}</button>
}

export function Skeleton({ h = 120 }: { h?: number }) { return <div className="skeleton w-full" style={{ height: h }} aria-busy="true" /> }

export function Badge({ risk, children }: { risk?: 'Red' | 'Amber' | 'Green' | string; children: ReactNode }) {
  const c = risk === 'Red' ? 'bg-risk-red text-white' : risk === 'Amber' ? 'bg-risk-amber text-[#241904]' : risk === 'Green' ? 'bg-risk-green text-white' : 'bg-accent-s text-accent-d'
  return <span className={cx('inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-bold', c)}>{children}</span>
}

export function downloadCSV(name: string, rows: Record<string, any>[]) {
  if (!rows.length) return
  const cols = Object.keys(rows[0])
  const csv = [cols.join(','), ...rows.map(r => cols.map(c => JSON.stringify(r[c] ?? '')).join(','))].join('\n')
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); a.download = name; a.click()
}
export const CsvBtn = ({ name, rows }: { name: string; rows: Record<string, any>[] }) => <Btn kind="ghost" small onClick={() => downloadCSV(name, rows)}><Download size={14} /> CSV</Btn>

type Col = { k: string; l?: string; f?: (v: any, r: any) => ReactNode }
export function DataTable({ rows, cols, max = 400 }: { rows: Record<string, any>[]; cols?: Col[]; max?: number }) {
  const cs: Col[] = cols ?? (rows[0] ? Object.keys(rows[0]).map(k => ({ k })) : [])
  return (
    <div className="max-h-[420px] overflow-auto rounded-xl border border-rule">
      <table className="t"><thead><tr>{cs.map(c => <th key={c.k}>{c.l ?? c.k}</th>)}</tr></thead>
        <tbody>{rows.slice(0, max).map((r, i) => <tr key={i}>{cs.map(c => <td key={c.k} className="num">{c.f ? c.f(r[c.k], r) : typeof r[c.k] === 'number' ? (Number.isInteger(r[c.k]) ? r[c.k] : r[c.k].toFixed(3)) : String(r[c.k] ?? '–')}</td>)}</tr>)}</tbody></table>
    </div>
  )
}

// ---------------------------------------------------------------- toasts
type T = { id: number; msg: string; kind: 'error' | 'ok' }
const ToastCtx = createContext<(m: string, k?: 'error' | 'ok') => void>(() => {})
export const useToast = () => useContext(ToastCtx)
export function Toaster({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<T[]>([])
  const push = useMemo(() => (msg: string, kind: 'error' | 'ok' = 'ok') => {
    const id = Date.now() + Math.random()
    setItems(s => [...s.slice(-3), { id, msg, kind }])
    setTimeout(() => setItems(s => s.filter(x => x.id !== id)), 5500)
  }, [])
  useEffect(() => { setToast(push) }, [push])
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="fixed bottom-4 right-4 z-[100] flex max-w-[92vw] flex-col gap-2" aria-live="polite">
        {items.map(t => <div key={t.id} className={cx('rounded-xl border px-4 py-3 text-[14px] shadow-lg', t.kind === 'error' ? 'border-risk-red bg-red-s' : 'border-accent bg-accent-s')}>{t.msg}</div>)}
      </div>
    </ToastCtx.Provider>
  )
}

/** Live status feed for a running job (trial-by-trial messages). */
export function JobLog({ lines }: { lines: string[] }) {
  if (!lines.length) return null
  return <div className="mt-3 max-h-36 overflow-auto rounded-xl bg-tint p-3 font-mono text-[12px] text-muted">{lines.slice(-30).map((l, i) => <div key={i}>{l}</div>)}</div>
}
