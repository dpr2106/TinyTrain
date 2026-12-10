import type { EngineErrorInfo } from '../../../shared/types'

type Json = Record<string, unknown>

export function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export function formatCell(value: unknown): string {
  if (value === null || value === undefined) {
    return '—'
  }
  if (typeof value === 'boolean') {
    return value ? 'true' : 'false'
  }
  if (typeof value === 'number') {
    return Number.isInteger(value) ? String(value) : value.toFixed(4)
  }
  return String(value)
}

export function pct(value: unknown): string {
  const numeric = asNumber(value)
  return numeric === null ? '—' : `${(numeric * 100).toFixed(1)}%`
}

export function fixed(value: unknown, digits = 3): string {
  const numeric = asNumber(value)
  return numeric === null ? '—' : numeric.toFixed(digits)
}

export function prettyModel(id: string): string {
  return id
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ')
}

export function friendlyError(info: EngineErrorInfo): string {
  switch (info.kind) {
    case 'dataset.not_found':
      return 'That file could not be found. It may have been moved, renamed, or deleted.'
    case 'dataset.empty':
      return 'That file has no rows to train on.'
    case 'dataset.parse_error':
      return info.message || 'That file could not be parsed as a CSV.'
    case 'model.incompatible':
      return 'That model does not support the selected task. Choose a different model or task.'
    case 'training.insufficient_data':
      return info.message || 'There is not enough usable data to train this model.'
    case 'training.cancelled':
      return 'Training was cancelled.'
    default:
      return info.message
  }
}

export function primaryMetric(run: Json): string {
  const metrics = run['metrics']
  if (!metrics || typeof metrics !== 'object') {
    return '—'
  }
  const entries = metrics as Record<string, unknown>
  if (run['task'] === 'regression') {
    const r2 = asNumber(entries['r2'])
    return r2 === null ? '—' : `R² ${r2.toFixed(3)}`
  }
  const accuracy = asNumber(entries['accuracy'])
  return accuracy === null ? '—' : `${(accuracy * 100).toFixed(1)}%`
}

export function formatDate(value: unknown): string {
  if (typeof value !== 'string') {
    return '—'
  }
  const parsed = new Date(value)
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString()
}

export function formatRelativeTime(value: unknown, now = Date.now()): string {
  if (typeof value !== 'string') {
    return '—'
  }
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) {
    return value
  }
  const seconds = Math.round((now - parsed.getTime()) / 1000)
  const abs = Math.abs(seconds)
  if (abs < 60) {
    return seconds >= 0 ? 'just now' : 'in a moment'
  }
  const units: Array<[number, string]> = [
    [60, 'minute'],
    [60, 'hour'],
    [24, 'day'],
    [7, 'week'],
    [4.345, 'month'],
    [12, 'year']
  ]
  let size = abs / 60
  let unit = 'minute'
  for (let index = 1; index < units.length; index += 1) {
    const [step, nextUnit] = units[index]!
    if (size < step) {
      break
    }
    size /= step
    unit = nextUnit
  }
  const rounded = Math.max(1, Math.round(size))
  const label = `${rounded} ${unit}${rounded === 1 ? '' : 's'}`
  return seconds >= 0 ? `${label} ago` : `in ${label}`
}

export function formatDuration(ms: unknown): string {
  const numeric = asNumber(ms)
  if (numeric === null) {
    return '—'
  }
  if (numeric < 1000) {
    return `${Math.round(numeric)} ms`
  }
  if (numeric < 60_000) {
    return `${(numeric / 1000).toFixed(1)} s`
  }
  const minutes = Math.floor(numeric / 60_000)
  const seconds = Math.round((numeric % 60_000) / 1000)
  return `${minutes}m ${seconds}s`
}
