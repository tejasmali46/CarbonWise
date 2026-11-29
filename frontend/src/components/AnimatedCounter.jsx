import { useEffect, useState } from 'react'

export function AnimatedCounter({ value, decimals = 0, duration = 900, prefix = '', suffix = '' }) {
  const [display, setDisplay] = useState(0)

  useEffect(() => {
    const target = Number(value)
    if (!Number.isFinite(target)) return

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (prefersReduced) {
      setDisplay(target)
      return
    }

    let frameId = null
    const start = performance.now()

    const tick = (now) => {
      const progress = Math.min((now - start) / duration, 1)
      const eased = 1 - Math.pow(1 - progress, 3)
      setDisplay(target * eased)
      if (progress < 1) {
        frameId = requestAnimationFrame(tick)
      }
    }

    frameId = requestAnimationFrame(tick)
    return () => {
      if (frameId) cancelAnimationFrame(frameId)
    }
  }, [value, duration])

  const formatted = Number(display).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })

  return (
    <span className="tabular">
      {prefix}
      {formatted}
      {suffix}
    </span>
  )
}
