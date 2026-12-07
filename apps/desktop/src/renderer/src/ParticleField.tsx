import { useEffect, useRef, type JSX } from 'react'

interface Particle {
  x: number
  y: number
  vx: number
  vy: number
  r: number
  color: string
}

const TONES = ['94, 234, 212', '56, 189, 248', '129, 140, 248', '192, 132, 252'] as const
const LINK_DISTANCE = 132
const CURSOR_DISTANCE = 185
const PUSH_RADIUS = 112

export default function ParticleField(): JSX.Element {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) {
      return
    }
    const context = canvas.getContext('2d')
    if (!context) {
      return
    }

    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const pointer = { x: -9999, y: -9999, active: false }
    let width = 0
    let height = 0
    let particles: Particle[] = []
    let frame = 0

    const spawn = (): Particle => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.16,
      vy: (Math.random() - 0.5) * 0.16,
      r: 0.6 + Math.random() * 1.5,
      color: TONES[Math.floor(Math.random() * TONES.length)] ?? TONES[0]
    })

    const resize = (): void => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      width = window.innerWidth
      height = window.innerHeight
      canvas.width = Math.floor(width * dpr)
      canvas.height = Math.floor(height * dpr)
      canvas.style.width = `${width}px`
      canvas.style.height = `${height}px`
      context.setTransform(dpr, 0, 0, dpr, 0, 0)
      const count = Math.round(Math.min(92, Math.max(34, (width * height) / 24000)))
      particles = Array.from({ length: count }, spawn)
    }

    const drawLinks = (): void => {
      for (let i = 0; i < particles.length; i += 1) {
        const a = particles[i]
        if (!a) {
          continue
        }
        for (let j = i + 1; j < particles.length; j += 1) {
          const b = particles[j]
          if (!b) {
            continue
          }
          const dist = Math.hypot(a.x - b.x, a.y - b.y)
          if (dist < LINK_DISTANCE) {
            const alpha = (1 - dist / LINK_DISTANCE) * 0.16
            context.strokeStyle = `rgba(129, 168, 220, ${alpha})`
            context.lineWidth = 0.6
            context.beginPath()
            context.moveTo(a.x, a.y)
            context.lineTo(b.x, b.y)
            context.stroke()
          }
        }
      }
    }

    const draw = (): void => {
      context.clearRect(0, 0, width, height)

      if (pointer.active) {
        const halo = context.createRadialGradient(
          pointer.x,
          pointer.y,
          0,
          pointer.x,
          pointer.y,
          180
        )
        halo.addColorStop(0, 'rgba(94, 234, 212, 0.17)')
        halo.addColorStop(0.42, 'rgba(56, 189, 248, 0.06)')
        halo.addColorStop(1, 'rgba(56, 189, 248, 0)')
        context.fillStyle = halo
        context.beginPath()
        context.arc(pointer.x, pointer.y, 180, 0, Math.PI * 2)
        context.fill()
      }

      drawLinks()

      if (pointer.active) {
        for (const p of particles) {
          const dist = Math.hypot(p.x - pointer.x, p.y - pointer.y)
          if (dist < CURSOR_DISTANCE && dist > 0.001) {
            const alpha = (1 - dist / CURSOR_DISTANCE) * 0.5
            context.strokeStyle = `rgba(94, 234, 212, ${alpha})`
            context.lineWidth = 0.7
            context.beginPath()
            context.moveTo(p.x, p.y)
            context.lineTo(pointer.x, pointer.y)
            context.stroke()
          }
        }
      }

      for (const p of particles) {
        context.fillStyle = `rgba(${p.color}, 0.85)`
        context.beginPath()
        context.arc(p.x, p.y, p.r, 0, Math.PI * 2)
        context.fill()
      }

      if (pointer.active) {
        context.fillStyle = 'rgba(94, 234, 212, 0.9)'
        context.beginPath()
        context.arc(pointer.x, pointer.y, 2.4, 0, Math.PI * 2)
        context.fill()
      }
    }

    const step = (): void => {
      if (document.hidden) {
        frame = requestAnimationFrame(step)
        return
      }
      for (const p of particles) {
        if (pointer.active) {
          const dx = p.x - pointer.x
          const dy = p.y - pointer.y
          const dist = Math.hypot(dx, dy)
          if (dist < PUSH_RADIUS && dist > 0.001) {
            const force = ((PUSH_RADIUS - dist) / PUSH_RADIUS) * 0.06
            p.vx += (dx / dist) * force
            p.vy += (dy / dist) * force
          }
        }
        p.vx = p.vx * 0.999 + (Math.random() - 0.5) * 0.004
        p.vy = p.vy * 0.999 + (Math.random() - 0.5) * 0.004
        p.x += p.vx
        p.y += p.vy
        if (p.x < -20) {
          p.x = width + 20
        } else if (p.x > width + 20) {
          p.x = -20
        }
        if (p.y < -20) {
          p.y = height + 20
        } else if (p.y > height + 20) {
          p.y = -20
        }
      }
      draw()
      frame = requestAnimationFrame(step)
    }

    const onMove = (event: PointerEvent): void => {
      pointer.x = event.clientX
      pointer.y = event.clientY
      pointer.active = true
    }
    const onLeave = (): void => {
      pointer.active = false
    }

    resize()
    window.addEventListener('resize', resize)

    if (reduceMotion) {
      draw()
    } else {
      window.addEventListener('pointermove', onMove, { passive: true })
      window.addEventListener('pointerleave', onLeave)
      window.addEventListener('blur', onLeave)
      frame = requestAnimationFrame(step)
    }

    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener('resize', resize)
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerleave', onLeave)
      window.removeEventListener('blur', onLeave)
    }
  }, [])

  return <canvas ref={canvasRef} className="particle-field" aria-hidden="true" />
}
