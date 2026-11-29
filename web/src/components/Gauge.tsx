/** Semi-circular risk gauge with the Amber / Red thresholds marked. */
export default function Gauge({ p, amber = 0.2, red = 0.4, label }: { p: number; amber?: number; red?: number; label?: string }) {
  const R = 80, C = 100
  const ang = (v: number) => Math.PI * (1 - Math.min(Math.max(v, 0), 0.8) / 0.8)
  const pt = (v: number, r = R) => [C + r * Math.cos(ang(v)), C - r * Math.sin(ang(v))]
  const arc = (a: number, b: number, col: string) => { const [x1, y1] = pt(a), [x2, y2] = pt(b); return <path d={`M${x1},${y1} A${R},${R} 0 0 1 ${x2},${y2}`} stroke={col} strokeWidth={16} fill="none" /> }
  const [nx, ny] = pt(p, R - 22)
  const col = p >= red ? 'var(--red)' : p >= amber ? 'var(--amber)' : 'var(--green)'
  return (
    <svg viewBox="0 0 200 138" className="w-full max-w-[280px]" role="img" aria-label={`Failure probability ${(p * 100).toFixed(0)} percent`}>
      {arc(0, amber, 'var(--green)')}{arc(amber, red, 'var(--amber)')}{arc(red, 0.8, 'var(--red)')}
      <line x1={C} y1={C} x2={nx} y2={ny} stroke="var(--ink)" strokeWidth={3.5} strokeLinecap="round" /><circle cx={C} cy={C} r={7} fill="var(--ink)" />
      <text x={C} y={C + 30} textAnchor="middle" fontSize="22" fontWeight="800" fill={col} className="display">{(p * 100).toFixed(0)}%</text>
      {label && <text x={C} y={C + 42} textAnchor="middle" fontSize="9" fill="var(--muted)">{label}</text>}
    </svg>
  )
}
