import { useEffect, useRef, useState } from 'react'

/** Number that counts up when it appears (skipped when the user prefers reduced motion). */
export function CountUp({ value, decimals = 0, suffix = '', prefix = '' }: { value: number; decimals?: number; suffix?: string; prefix?: string }) {
  const [v, setV] = useState(0)
  const raf = useRef(0)
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { setV(value); return }
    const t0 = performance.now(), dur = 900
    const tick = (t: number) => { const k = Math.min(1, (t - t0) / dur); setV(value * (1 - Math.pow(1 - k, 3))); if (k < 1) raf.current = requestAnimationFrame(tick) }
    raf.current = requestAnimationFrame(tick)
    const done = setTimeout(() => setV(value), dur + 150)   // always end on the true value (also if frames are paused, e.g. screenshots)
    return () => { cancelAnimationFrame(raf.current); clearTimeout(done) }
  }, [value])
  return <>{prefix}{v.toFixed(decimals)}{suffix}</>
}

/** Animated paddy-field scene: drifting clouds, falling rain, swaying rice, turning sun. Pure SVG, theme-aware. */
export function RiceHeroArt({ className = '' }: { className?: string }) {
  const plants = Array.from({ length: 26 }, (_, i) => ({ x: 22 + i * 24.5, h: 46 + ((i * 37) % 26), d: (i % 7) * 0.35 }))
  return (
    <svg viewBox="0 0 640 300" className={className} role="img" aria-label="Rice field under monsoon clouds">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="var(--accent-s)" /><stop offset="1" stopColor="var(--gold-s)" /></linearGradient>
        <linearGradient id="water" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="var(--accent)" stopOpacity=".35" /><stop offset="1" stopColor="var(--accent)" stopOpacity=".7" /></linearGradient>
      </defs>
      <rect width="640" height="300" rx="22" fill="url(#sky)" />
      <g transform="translate(500 70)"><g className="sun-rays">{Array.from({ length: 12 }, (_, i) => <rect key={i} x="-2" y="-52" width="4" height="16" rx="2" fill="var(--gold)" transform={`rotate(${i * 30})`} />)}</g><circle r="28" fill="var(--gold)" /></g>
      <g className="drift" opacity=".95"><ellipse cx="170" cy="62" rx="62" ry="22" fill="var(--card)" /><ellipse cx="205" cy="50" rx="44" ry="22" fill="var(--card)" /><ellipse cx="135" cy="54" rx="38" ry="18" fill="var(--card)" /></g>
      <g className="drift" style={{ animationDuration: '12s', animationDirection: 'alternate-reverse' }} opacity=".9"><ellipse cx="380" cy="96" rx="52" ry="18" fill="var(--card)" /><ellipse cx="408" cy="86" rx="36" ry="17" fill="var(--card)" /></g>
      {Array.from({ length: 16 }, (_, i) => <line key={i} className="rain-drop" x1={90 + i * 24} y1="100" x2={84 + i * 24} y2="116" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" style={{ animationDelay: `${(i % 8) * 0.2}s` }} />)}
      <path d="M0 190 Q120 150 240 180 T480 170 T640 185 V300 H0Z" fill="var(--accent)" opacity=".25" />
      <rect y="196" width="640" height="104" fill="url(#water)" />
      {[0, 1].map(r => plants.map((p, i) => (
        <g key={`${r}-${i}`} className="sway" style={{ animationDelay: `${p.d + r * 0.4}s` }} transform={`translate(${p.x + r * 12} ${r ? 292 : 262})`}>
          <path d={`M0 0 Q-6 -${p.h / 2} -9 -${p.h}`} stroke="var(--accent-d)" strokeWidth="2.6" fill="none" strokeLinecap="round" />
          <path d={`M0 0 Q2 -${p.h / 2} 4 -${p.h + 8}`} stroke="var(--accent)" strokeWidth="2.6" fill="none" strokeLinecap="round" />
          <path d={`M0 0 Q9 -${p.h / 2.4} 13 -${p.h - 8}`} stroke="var(--accent-d)" strokeWidth="2.4" fill="none" strokeLinecap="round" />
          {i % 3 === 0 && <ellipse cx="4" cy={-p.h - 12} rx="3" ry="8" fill="var(--gold)" />}
        </g>)))}
    </svg>
  )
}

const STAGE_LABEL: Record<string, string> = { pre: 'Nursery', early: 'Tillering', mid: 'Flowering', late: 'Grain filling' }
export const stageLabel = (s: string) => STAGE_LABEL[s] ?? s

/** Small drawing of each rice growth stage: nursery seedlings, tillering, flowering panicle, ripe grain. */
export function StageArt({ stage, size = 56 }: { stage: 'pre' | 'early' | 'mid' | 'late' | string; size?: number }) {
  const g = (d: string, c = 'var(--accent)', w = 3) => <path d={d} stroke={c} strokeWidth={w} fill="none" strokeLinecap="round" />
  return (
    <svg viewBox="0 0 64 64" width={size} height={size} role="img" aria-label={stageLabel(stage)}>
      <rect width="64" height="64" rx="16" fill="var(--accent-s)" />
      <rect y="46" width="64" height="18" rx="0" fill="var(--accent)" opacity=".35" />
      {stage === 'pre' && <g className="grow-in">{g('M20 48 Q18 38 16 32')}{g('M28 48 Q28 36 30 28', 'var(--accent-d)')}{g('M38 48 Q40 38 44 33')}{g('M46 48 Q47 40 49 36', 'var(--accent-d)', 2.5)}</g>}
      {stage === 'early' && <g className="grow-in">{g('M32 50 Q26 36 14 26')}{g('M32 50 Q30 34 24 18', 'var(--accent-d)')}{g('M32 50 Q34 32 36 14')}{g('M32 50 Q40 36 48 20', 'var(--accent-d)')}{g('M32 50 Q42 40 54 32')}</g>}
      {stage === 'mid' && <g className="grow-in">{g('M32 50 Q30 34 31 16', 'var(--accent-d)')}{g('M32 50 Q22 40 14 28')}{g('M32 50 Q42 40 50 28', 'var(--accent-d)')}{[[31, 10], [27, 14], [35, 14], [29, 19], [34, 20]].map(([x, y], i) => <circle key={i} cx={x} cy={y} r="2.6" fill="var(--gold)" />)}</g>}
      {stage === 'late' && <g className="grow-in">{g('M30 50 Q30 30 38 14', 'var(--accent-d)')}{g('M30 50 Q20 40 12 30')}{[[38, 13], [42, 17], [36, 18], [40, 22], [34, 23], [38, 27]].map(([x, y], i) => <ellipse key={i} cx={x} cy={y} rx="3" ry="5" fill="var(--gold)" transform={`rotate(25 ${x} ${y})`} />)}</g>}
    </svg>
  )
}
