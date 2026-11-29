// Module-level caches for data every page needs (loaded once, shared).
import { useEffect, useState } from 'react'
import { api } from './api'

const cache: Record<string, Promise<any>> = {}
export const once = <T,>(key: string, f: () => Promise<T>): Promise<T> => (cache[key] ??= f())
export function useOnce<T>(key: string, f: () => Promise<T>): T | null {
  const [v, setV] = useState<T | null>(null)
  useEffect(() => { once(key, f).then(setV).catch(() => {}) }, [key])
  return v
}
export const useMeta = () => useOnce<any>('meta', () => api('/api/meta'))
export const useDistricts = () => useOnce<any>('districts', () => api('/api/districts'))
export const useColumns = () => useOnce<any>('columns', () => api('/api/data/columns'))
export const useGeo = () => useOnce<any>('geo', async () => {
  const [d, s] = await Promise.all([fetch('/api/geo/districts').then(r => r.json()), fetch('/api/geo/states').then(r => r.json())])
  return { districts: d, states: s }
})
