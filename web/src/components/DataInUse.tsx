import { Card } from './ui'
import { useMeta } from '../lib/store'

const Y0 = 1990, Y1 = 2026.9
const pos = (y: number) => `${((y - Y0) / (Y1 - Y0)) * 100}%`

/** What data the model uses and how current it is: one picture, plus the honest reason for the long history. */
export default function DataInUse() {
  const m = useMeta()
  const last = m?.label_years?.[1] ?? 2022
  const rows = [
    { name: 'Weather (daily)', from: 1990, to: 2026.83, note: `to ${m?.weather_last_date ?? '31 Oct 2026'}: current`, cls: 'bg-accent' },
    { name: 'District yields', from: 1990, to: last + 1, note: `to ${last}: latest published`, cls: 'bg-gold' },
    { name: 'Model trained on', from: 1990, to: last + 1, note: `1990–${last}`, cls: 'bg-[#3a7ca5]' },
    { name: 'Tested on unseen years', from: 2016, to: last + 1, note: `2016–${last}`, cls: 'bg-risk-red' },
  ]
  return (
    <Card title="Data in use" sub="How current it is, and why the history starts in 1990">
      <div className="space-y-2.5">
        {rows.map(r => (
          <div key={r.name} className="grid grid-cols-[130px_1fr] items-center gap-3 sm:grid-cols-[170px_1fr]">
            <span className="text-[13px] font-semibold">{r.name}</span>
            <div className="relative h-7 rounded-lg bg-tint">
              <div className={`absolute top-0 h-7 rounded-lg ${r.cls} grow-bar`} style={{ left: pos(r.from), width: `calc(${pos(r.to)} - ${pos(r.from)})` }} />
              <span className="absolute inset-y-0 left-2 flex items-center text-[11.5px] font-bold text-white mix-blend-normal [text-shadow:0_1px_2px_rgb(0_0_0/.45)]" style={{ left: `calc(${pos(r.from)} + 8px)` }}>{r.note}</span>
            </div>
          </div>))}
        <div className="grid grid-cols-[130px_1fr] gap-3 sm:grid-cols-[170px_1fr]"><span /><div className="flex justify-between text-[11px] text-muted"><span>1990</span><span>2000</span><span>2010</span><span>2020</span><span>2026</span></div></div>
      </div>
      <ul className="mt-3 space-y-1.5 text-[13.5px]">
        <li><b>Why start in 1990?</b> Failures are rare: {m ? m.failures_total.toLocaleString() : '…'} in {m ? m.labelled_rows.toLocaleString() : '…'} seasons. 2016–{last} alone has only {m ? m.failures_recent : '…'}. A long history gives the model enough failures to learn from.</li>
        <li><b>Why test on 2016–{last}?</b> It is the newest data with published yields, and the model never saw it while learning.</li>
        <li><b>Why a fixed 1990–2004 drought reference?</b> So no tested year leaks into it. The season story on Home compares 2026 with the recent 2006–2025 average.</li>
      </ul>
    </Card>
  )
}
