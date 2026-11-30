import { Component, ReactNode, Suspense, lazy, useEffect, useMemo, useState } from 'react'
import { NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { Sprout, Database, Sigma, BarChart3, Wand2, Scissors, FlaskConical, Target, MapPinned, ServerCog, Info, Moon, Sun, Menu, X, Search, Code2, Check, LineChart, ArrowLeft, ArrowRight } from 'lucide-react'
import { Skeleton, cx } from './components/ui'
import { useApi, useLocal } from './lib/hooks'
import { useMeta } from './lib/store'

const Home = lazy(() => import('./pages/Home'))
const Dataset = lazy(() => import('./pages/Dataset'))
const Statistics = lazy(() => import('./pages/Statistics'))
const Explore = lazy(() => import('./pages/Explore'))
const Prepare = lazy(() => import('./pages/Prepare'))
const SplitCV = lazy(() => import('./pages/SplitCV'))
const Classification = lazy(() => import('./pages/Classification'))
const Regression = lazy(() => import('./pages/Regression'))
const Evaluate = lazy(() => import('./pages/Evaluate'))
const Predict = lazy(() => import('./pages/Predict'))
const Deploy = lazy(() => import('./pages/Deploy'))
const About = lazy(() => import('./pages/About'))

// Sidebar = the ML workflow, A to I, matching the exam rubric.
export const NAV = [
  { to: '/', label: 'Home', tag: 'I', icon: Sprout, hint: 'Problem & live 2026 map' },
  { to: '/dataset', label: 'Dataset', tag: 'A', icon: Database, hint: 'Sources & attributes' },
  { to: '/statistics', label: 'Statistics', tag: 'B', icon: Sigma, hint: 'Descriptive summary' },
  { to: '/explore', label: 'Explore', tag: 'C', icon: BarChart3, hint: 'Charts & BI' },
  { to: '/prepare', label: 'Prepare', tag: 'D', icon: Wand2, hint: 'Cleaning, PCA, clusters' },
  { to: '/split-cv', label: 'Split & CV', tag: 'E', icon: Scissors, hint: 'Cross-validation' },
  { to: '/classification', label: 'Classification', tag: 'F1', icon: FlaskConical, hint: 'Will it fail? Train, graphs' },
  { to: '/regression', label: 'Regression', tag: 'F2', icon: LineChart, hint: 'How big a change? Train, graphs' },
  { to: '/evaluate', label: 'Evaluate', tag: 'G', icon: Target, hint: 'Metrics on unseen data' },
  { to: '/predict', label: 'Predict', tag: '★', icon: MapPinned, hint: 'Check my crop, what-if' },
  { to: '/deploy', label: 'Deploy & Ethics', tag: 'H', icon: ServerCog, hint: 'Production & fairness' },
  { to: '/about', label: 'About', tag: '', icon: Info, hint: 'Team & references' },
]

// Sidebar sections: where you are in the ML workflow.
const GROUPS = [
  { title: 'Forecast', color: 'var(--gold)', items: ['/'] },
  { title: 'Understand the data', color: 'var(--accent)', items: ['/dataset', '/statistics', '/explore', '/prepare'] },
  { title: 'Build the model', color: '#3a7ca5', items: ['/split-cv', '/classification', '/regression', '/evaluate'] },
  { title: 'Use it', color: 'var(--red)', items: ['/predict', '/deploy', '/about'] },
]

class Boundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  componentDidCatch(err: Error) { console.error('page crashed:', err) }
  render() {
    if (!this.state.err) return this.props.children
    return (
      <div className="mx-auto max-w-xl rounded-card border border-risk-red/40 bg-red-s p-6 text-center">
        <h2 className="display text-xl font-bold">This page hit a problem</h2>
        <p className="mt-2 text-[14px] text-muted">{this.state.err.message}</p>
        <div className="mt-4 flex justify-center gap-2"><button onClick={() => this.setState({ err: null })} className="rounded-xl bg-accent px-4 py-2 font-semibold text-white dark:text-[#06140e]">Try again</button><a href="/" className="rounded-xl border border-rule bg-card px-4 py-2 font-semibold">Go home</a></div>
      </div>)
  }
}

function StepNav({ path }: { path: string }) {
  const i = NAV.findIndex(n => n.to === path)
  if (i < 0) return null
  const prev = NAV[i - 1], next = NAV[i + 1]
  const card = (n: (typeof NAV)[number], dir: 'prev' | 'next') => (
    <NavLink to={n.to} className={cx('lift group flex flex-1 items-center gap-3 rounded-2xl border border-rule bg-card p-4', dir === 'next' && 'justify-end text-right')}>
      {dir === 'prev' && <ArrowLeft size={18} className="text-muted transition group-hover:-translate-x-1 group-hover:text-accent" />}
      <span><span className="block text-[11px] font-bold uppercase tracking-widest text-muted">{dir === 'next' ? 'Next step' : 'Previous'}</span><span className="display text-[16px] font-bold">{n.label}</span><span className="block text-[12.5px] text-muted">{n.hint}</span></span>
      {dir === 'next' && <ArrowRight size={18} className="text-accent transition group-hover:translate-x-1" />}
    </NavLink>)
  return <div className="mt-10 flex flex-col gap-3 sm:flex-row">{prev ? card(prev, 'prev') : <span className="flex-1" />}{next ? card(next, 'next') : <span className="flex-1" />}</div>
}

export default function App() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'))
  const [open, setOpen] = useState(false)
  const [pal, setPal] = useState(false)
  const [seen, setSeen] = useLocal<string[]>('visited', [])
  const loc = useLocation()
  const meta = useMeta()
  const nav = useNavigate()

  useEffect(() => { document.documentElement.classList.toggle('dark', dark); try { localStorage.setItem('theme', dark ? 'dark' : 'light') } catch {} }, [dark])
  useEffect(() => { setOpen(false); window.scrollTo(0, 0); if (!seen.includes(loc.pathname)) setSeen([...seen, loc.pathname]) }, [loc.pathname])
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setPal(p => !p) } if (e.key === 'Escape') setPal(false) }
    window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k)
  }, [])

  const live = useApi<any>('/api/map/risk?year=2026', undefined, [])
  const c = live.data?.counts
  const total = c ? c.Red + c.Amber + c.Green : 0
  const done = NAV.filter(n => seen.includes(n.to)).length
  const item = (n: (typeof NAV)[number]) => {
    const visited = seen.includes(n.to) && n.to !== loc.pathname
    return (
      <NavLink key={n.to} to={n.to} end={n.to === '/'} className={({ isActive }) => cx('group relative flex items-center gap-3 rounded-xl py-2 pl-3 pr-2.5 transition-all duration-200 hover:translate-x-0.5', isActive ? 'bg-gradient-to-r from-accent-s to-transparent text-accent-d' : 'text-ink hover:bg-tint')}>
        {({ isActive }) => (<>
          <span className={cx('absolute left-0 top-1/2 h-0 w-1 -translate-y-1/2 rounded-r-full bg-accent transition-all duration-200', isActive && 'h-6')} />
          <span className={cx('flex h-8 w-8 shrink-0 items-center justify-center rounded-[10px] text-[11.5px] font-extrabold transition', isActive ? 'bg-accent text-white shadow-md dark:text-[#06140e]' : visited ? 'bg-accent-s text-accent-d ring-1 ring-accent/40' : 'bg-tint text-muted group-hover:bg-card group-hover:text-accent')}>
            {visited ? <Check size={15} /> : n.tag || <n.icon size={15} />}
          </span>
          <span className="min-w-0"><span className="block text-[14px] font-semibold leading-tight">{n.label}</span><span className="block truncate text-[11.5px] text-muted">{n.hint}</span></span>
        </>)}
      </NavLink>
    )
  }
  const side = (
    <nav aria-label="Workflow" className="flex h-full flex-col gap-1 p-3">
      <div className="mb-1 rounded-xl border border-rule bg-tint p-3">
        <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-widest text-muted"><span>Your progress</span><span className="num text-accent-d">{done}/{NAV.length}</span></div>
        <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-rule"><div className="h-full rounded-full bg-gradient-to-r from-accent to-gold transition-all duration-500" style={{ width: `${(done / NAV.length) * 100}%` }} /></div>
      </div>
      {GROUPS.map(g => (
        <div key={g.title} className="mt-2">
          <div className="mb-1 flex items-center gap-2 px-2 text-[10.5px] font-extrabold uppercase tracking-[.14em] text-muted"><span className="h-1.5 w-1.5 rounded-full" style={{ background: g.color }} />{g.title}</div>
          {g.items.map(path => item(NAV.find(n => n.to === path)!))}
        </div>
      ))}
      <div className="mt-auto rounded-xl border border-rule bg-gradient-to-br from-accent-s to-tint p-3">
        <div className="text-[11px] font-bold uppercase tracking-widest text-accent-d">Rice · 2026 forecast</div>
        {c ? <>
          <div className="mt-2 flex h-2.5 overflow-hidden rounded-full">
            <span style={{ width: `${c.Red / total * 100}%`, background: 'var(--red)' }} /><span style={{ width: `${c.Amber / total * 100}%`, background: 'var(--amber)' }} /><span style={{ flex: 1, background: 'var(--green)' }} />
          </div>
          <div className="mt-1.5 flex justify-between text-[12px] font-semibold"><span className="text-risk-red">{c.Red} Red</span><span className="text-risk-amber">{c.Amber} Amber</span><span className="text-risk-green">{c.Green} Green</span></div>
        </> : <div className="skeleton mt-2 h-6" />}
        <div className="mt-2 text-[11px] text-muted">{meta ? `Model v${meta.model_version}` : '…'}</div>
      </div>
    </nav>
  )

  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[200] focus:rounded-lg focus:bg-gold focus:px-3 focus:py-2">Skip to content</a>
      <header className="sticky top-0 z-40 border-b border-rule bg-bg/85 backdrop-blur">
        <div className="flex h-14 items-center gap-3 px-3 sm:px-5">
          <button className="rounded-lg p-2 hover:bg-tint lg:hidden" onClick={() => setOpen(!open)} aria-label="Menu">{open ? <X size={20} /> : <Menu size={20} />}</button>
          <NavLink to="/" className="flex items-center gap-2.5 font-display text-[17px] font-extrabold">
            <span className="flex h-8 w-8 items-center justify-center rounded-[10px] bg-accent text-white dark:text-[#06140e]"><Sprout size={18} /></span>
            <span className="hidden sm:inline">Rice Failure Early Warning</span><span className="sm:hidden">Rice EWS</span>
          </NavLink>
          <div className="ml-auto flex items-center gap-1.5">
            <button onClick={() => setPal(true)} className="hidden items-center gap-2 rounded-xl border border-rule px-3 py-1.5 text-[13px] text-muted hover:bg-tint sm:flex"><Search size={14} /> Jump to… <kbd className="rounded bg-tint px-1.5 text-[11px]">⌘K</kbd></button>
            {meta && <span className="hidden items-center gap-2 rounded-full bg-accent-s px-3 py-1 text-[12px] font-semibold text-accent-d md:inline-flex"><span className="live-dot h-2 w-2 rounded-full bg-risk-red" />Live · weather to {meta.weather_last_date}</span>}
            <a href="https://github.com/" target="_blank" rel="noreferrer" className="rounded-lg p-2 text-muted hover:bg-tint" aria-label="GitHub"><Code2 size={18} /></a>
            <button onClick={() => setDark(!dark)} className="rounded-lg p-2 text-muted hover:bg-tint" aria-label="Toggle dark mode">{dark ? <Sun size={18} /> : <Moon size={18} />}</button>
          </div>
        </div>
      </header>
      <div className="lg:grid lg:grid-cols-[244px_minmax(0,1fr)]">
        <aside className="sticky top-14 hidden h-[calc(100vh-56px)] overflow-y-auto border-r border-rule lg:block">{side}</aside>
        {open && <div className="fixed inset-x-0 bottom-0 top-14 z-30 overflow-y-auto bg-bg lg:hidden">{side}</div>}
        <main id="main" className="mx-auto w-full max-w-[1240px] px-4 py-6 sm:px-6 lg:py-8">
          <Suspense fallback={<div className="space-y-4"><Skeleton h={60} /><Skeleton h={320} /></div>}>
            <div key={loc.pathname} className="page-in"><Boundary key={loc.pathname}><Routes>
              <Route path="/" element={<Home />} /><Route path="/dataset" element={<Dataset />} /><Route path="/statistics" element={<Statistics />} />
              <Route path="/explore" element={<Explore />} /><Route path="/prepare" element={<Prepare />} /><Route path="/split-cv" element={<SplitCV />} />
              <Route path="/classification" element={<Classification />} /><Route path="/regression" element={<Regression />} /><Route path="/train" element={<Classification />} /><Route path="/evaluate" element={<Evaluate />} /><Route path="/predict" element={<Predict />} />
              <Route path="/deploy" element={<Deploy />} /><Route path="/about" element={<About />} /><Route path="*" element={<Home />} />
            </Routes></Boundary><StepNav path={loc.pathname === '/train' ? '/classification' : loc.pathname} /></div>
          </Suspense>
          <footer className="mt-10 border-t border-rule pt-4 text-center text-[12.5px] text-muted">Made by Harshini Bhandary (202401040151) · Parth Shingane (202401040210) · Dhruv Bompilwar (202401040200) · MIT Academy of Engineering</footer>
        </main>
      </div>
      {pal && <Palette onClose={() => setPal(false)} go={(p) => { nav(p); setPal(false) }} />}
    </div>
  )
}

function Palette({ onClose, go }: { onClose: () => void; go: (p: string) => void }) {
  const [q, setQ] = useState('')
  const items = useMemo(() => NAV.filter(n => (n.label + n.hint + n.tag).toLowerCase().includes(q.toLowerCase())), [q])
  return (
    <div className="fixed inset-0 z-[150] flex items-start justify-center bg-black/40 p-4 pt-[15vh]" onClick={onClose}>
      <div className="w-full max-w-md overflow-hidden rounded-2xl border border-rule bg-card shadow-2xl" onClick={e => e.stopPropagation()}>
        <input autoFocus value={q} onChange={e => setQ(e.target.value)} onKeyDown={e => e.key === 'Enter' && items[0] && go(items[0].to)} placeholder="Jump to a page…" className="w-full border-b border-rule bg-transparent px-4 py-3.5 outline-none" />
        <ul className="max-h-72 overflow-auto p-1.5">{items.map(n => <li key={n.to}><button onClick={() => go(n.to)} className="flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left hover:bg-tint"><n.icon size={16} className="text-accent" /><span className="font-semibold">{n.label}</span><span className="text-[12px] text-muted">{n.hint}</span></button></li>)}</ul>
      </div>
    </div>
  )
}
