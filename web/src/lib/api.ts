// Thin fetch helper + job runner (SSE) used by every page. Errors surface as toasts.
type ToastFn = (msg: string, kind?: 'error' | 'ok') => void
let toast: ToastFn = () => {}
export const setToast = (f: ToastFn) => { toast = f }
export const notify = (m: string, k: 'error' | 'ok' = 'ok') => toast(m, k)

export async function api<T = any>(path: string, body?: unknown, opts: { silent?: boolean; signal?: AbortSignal } = {}): Promise<T> {
  try {
    const r = await fetch(path, { method: body === undefined ? 'GET' : 'POST', headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body), signal: opts.signal })
    if (!r.ok) {
      let msg = `Request failed (${r.status})`
      try { const j = await r.json(); msg = typeof j.detail === 'string' ? j.detail : Array.isArray(j.detail) ? j.detail.map((d: any) => `${d.loc?.slice(-1)}: ${d.msg}`).join('; ') : msg } catch {}
      throw new Error(msg)
    }
    return (await r.json()) as T
  } catch (e: any) {
    if (e.name === 'AbortError') throw e
    if (!opts.silent) toast(e.message || 'Network error', 'error')
    throw e
  }
}

export type JobEvent = { type: string; data: any; t: number }
/** Start a job (train / cv) and stream its progress; resolves with the finished job. */
export async function runJob(path: string, body: unknown, onEvent: (e: JobEvent) => void): Promise<any> {
  const job = await api(path, body)
  if (job.status === 'done') { onEvent({ type: 'status', data: { msg: 'served from cache' }, t: 0 }); return job }
  return new Promise((resolve, reject) => {
    const es = new EventSource(`/api/jobs/${job.id}/stream`)
    es.onmessage = async (m) => {
      const ev: JobEvent = JSON.parse(m.data)
      onEvent(ev)
      if (ev.type === 'done' || ev.type === 'error') {
        es.close()
        if (ev.type === 'error') { toast(ev.data.msg, 'error'); reject(new Error(ev.data.msg)) }
        else resolve(await api(`/api/jobs/${job.id}`))
      }
    }
    es.onerror = async () => {   // fall back to polling if the stream drops
      es.close()
      for (let i = 0; i < 120; i++) {
        const j = await api(`/api/jobs/${job.id}`, undefined, { silent: true })
        if (j.status === 'done') return resolve(j)
        if (j.status === 'error') { toast(j.error, 'error'); return reject(new Error(j.error)) }
        await new Promise(r => setTimeout(r, 1000))
      }
      reject(new Error('timeout'))
    }
  })
}

export const fmt = (v: number | null | undefined, d = 3) => (v === null || v === undefined || !isFinite(v as number) ? '–' : (v as number).toFixed(d))
export const pct = (v: number | null | undefined, d = 0) => (v === null || v === undefined || !isFinite(v as number) ? '–' : `${((v as number) * 100).toFixed(d)}%`)
export const inr = (v: number) => '₹' + Math.round(v).toLocaleString('en-IN')
