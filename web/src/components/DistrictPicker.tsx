import { useMemo, useState } from 'react'
import { LocateFixed } from 'lucide-react'
import { useDistricts } from '../lib/store'
import { notify } from '../lib/api'

/** Searchable district list + 'use my location' (nearest centroid, computed in the browser and never sent anywhere). */
export default function DistrictPicker({ value, onChange }: { value: number; onChange: (c: number) => void }) {
  const ds = useDistricts()
  const [q, setQ] = useState(''); const [open, setOpen] = useState(false)
  const items: any[] = ds?.items ?? []
  const cur = items.find(i => i.dist_code === value)
  const hits = useMemo(() => (q ? items.filter(i => (i.district + ' ' + i.state).toLowerCase().includes(q.toLowerCase())).slice(0, 8) : []), [q, items])
  const locate = () => {
    if (!navigator.geolocation) return notify('Location is not available in this browser', 'error')
    navigator.geolocation.getCurrentPosition(pos => {
      const { latitude: la, longitude: lo } = pos.coords
      let best: any = null, bd = 1e9
      items.forEach(i => { if (i.lat == null) return; const d = (i.lat - la) ** 2 + ((i.lon - lo) * Math.cos(la * Math.PI / 180)) ** 2; if (d < bd) { bd = d; best = i } })
      if (!best || bd > 9) return notify('No rice district found near you (nearest is more than ~300 km away)', 'error')
      onChange(best.dist_code); notify(`Nearest district: ${best.district}, ${best.state}`)
    }, () => notify('Location permission was denied', 'error'), { timeout: 8000 })
  }
  return (
    <div className="relative">
      <div className="flex gap-2">
        <input value={open ? q : cur ? `${cur.district}, ${cur.state}` : ''} onFocus={() => { setOpen(true); setQ('') }} onBlur={() => setTimeout(() => setOpen(false), 150)} onChange={e => setQ(e.target.value)} placeholder="Search a district…" aria-label="District"
          className="w-full rounded-xl border border-rule bg-card px-3 py-2 text-[14.5px] outline-none focus:border-accent" />
        <button type="button" onClick={locate} title="Use my location" aria-label="Use my location" className="rounded-xl border border-rule px-3 hover:bg-tint"><LocateFixed size={17} className="text-accent" /></button>
      </div>
      {open && hits.length > 0 && <ul className="absolute z-20 mt-1 w-full overflow-hidden rounded-xl border border-rule bg-card shadow-xl">{hits.map(h => <li key={h.dist_code}><button onMouseDown={() => { onChange(h.dist_code); setOpen(false) }} className="flex w-full justify-between px-3 py-2 text-left text-[14px] hover:bg-tint"><span>{h.district}</span><span className="text-muted">{h.state}</span></button></li>)}</ul>}
    </div>
  )
}
