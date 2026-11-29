import { useEffect, useRef } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'

export default function MathBlock({ tex, display = true }: { tex: string; display?: boolean }) {
  const r = useRef<HTMLSpanElement>(null)
  useEffect(() => { if (r.current) katex.render(tex, r.current, { displayMode: display, throwOnError: false }) }, [tex, display])
  return <span ref={r} />
}
