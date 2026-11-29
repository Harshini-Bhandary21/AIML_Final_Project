import { useEffect, useRef, useState } from 'react'
import { api } from './api'

/** Fetch on mount and whenever `deps` change; debounced, abortable, keeps the previous result while reloading. */
export function useApi<T = any>(path: string | null, body: unknown, deps: unknown[], delay = 0) {
  const [store, setStore] = useState<{ data: T; path: string } | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const seq = useRef(0)
  useEffect(() => {
    if (!path) return
    const id = ++seq.current
    const ctl = new AbortController()
    setLoading(true)
    const h = setTimeout(() => {
      api<T>(path, body, { signal: ctl.signal, silent: true })
        .then(d => { if (id === seq.current) { setStore({ data: d, path }); setError(null) } })
        .catch(e => { if (e.name !== 'AbortError' && id === seq.current) setError(e.message) })
        .finally(() => { if (id === seq.current) setLoading(false) })
    }, delay)
    return () => { clearTimeout(h); ctl.abort() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, ...deps])
  // data from a different request path (e.g. another chart type or run) must never be shown with the new selection
  const data = store && store.path === path ? store.data : null
  return { data, loading, error }
}

export function useLocal<T>(key: string, init: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => { try { const s = localStorage.getItem(key); return s ? JSON.parse(s) : init } catch { return init } })
  return [v, (n: T) => { setV(n); try { localStorage.setItem(key, JSON.stringify(n)) } catch {} }]
}
