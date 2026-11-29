import { useEffect, useRef, useState } from 'react'

export function ScrollReveal({ children, className = '' }) {
  const ref = useRef(null)
  const [visible, setVisible] = useState(false)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const checkInView = () => {
      const rect = el.getBoundingClientRect()
      if (rect.top < window.innerHeight * 1.15) {
        setVisible(true)
        return true
      }
      return false
    }
    if (checkInView()) return

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0]?.isIntersecting) {
          setVisible(true)
          observer.disconnect()
          window.removeEventListener('scroll', onScroll)
        }
      },
      { threshold: 0.02, rootMargin: '80px 0px' }
    )
    const onScroll = () => {
      if (checkInView()) {
        observer.disconnect()
        window.removeEventListener('scroll', onScroll)
      }
    }
    observer.observe(el)
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      observer.disconnect()
      window.removeEventListener('scroll', onScroll)
    }
  }, [])

  return (
    <div ref={ref} className={`reveal ${visible ? 'is-visible' : ''} ${className}`}>
      {children}
    </div>
  )
}
