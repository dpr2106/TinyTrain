import { describe, expect, it } from 'vitest'

import {
  asNumber,
  fixed,
  formatCell,
  formatDate,
  formatDuration,
  formatRelativeTime,
  friendlyError,
  pct,
  prettyModel,
  primaryMetric
} from './format'

describe('asNumber', () => {
  it('passes through finite numbers', () => {
    expect(asNumber(3.5)).toBe(3.5)
    expect(asNumber(0)).toBe(0)
  })

  it('rejects non-numbers and non-finite values', () => {
    expect(asNumber('3')).toBeNull()
    expect(asNumber(Number.NaN)).toBeNull()
    expect(asNumber(Number.POSITIVE_INFINITY)).toBeNull()
    expect(asNumber(null)).toBeNull()
  })
})

describe('formatCell', () => {
  it('renders empty cells as an em dash', () => {
    expect(formatCell(null)).toBe('—')
    expect(formatCell(undefined)).toBe('—')
  })

  it('renders booleans, integers, floats, and strings', () => {
    expect(formatCell(true)).toBe('true')
    expect(formatCell(false)).toBe('false')
    expect(formatCell(7)).toBe('7')
    expect(formatCell(7.123456)).toBe('7.1235')
    expect(formatCell('iris')).toBe('iris')
  })
})

describe('pct and fixed', () => {
  it('formats percentages and fixed decimals', () => {
    expect(pct(0.1234)).toBe('12.3%')
    expect(pct(null)).toBe('—')
    expect(fixed(0.12345)).toBe('0.123')
    expect(fixed(0.12345, 2)).toBe('0.12')
    expect(fixed('nope')).toBe('—')
  })
})

describe('prettyModel', () => {
  it('humanizes snake_case identifiers', () => {
    expect(prettyModel('random_forest_classifier')).toBe('Random Forest Classifier')
    expect(prettyModel('ridge_regression')).toBe('Ridge Regression')
  })
})

describe('friendlyError', () => {
  it('maps known error kinds to friendly copy', () => {
    expect(friendlyError({ message: 'x', kind: 'dataset.not_found' })).toContain('could not be found')
    expect(friendlyError({ message: 'bad csv', kind: 'dataset.parse_error' })).toBe('bad csv')
    expect(friendlyError({ message: 'x', kind: 'training.cancelled' })).toBe(
      'Training was cancelled.'
    )
  })

  it('falls back to the raw message', () => {
    expect(friendlyError({ message: 'boom' })).toBe('boom')
  })
})

describe('primaryMetric', () => {
  it('uses accuracy for classification runs', () => {
    expect(primaryMetric({ task: 'classification', metrics: { accuracy: 0.9123 } })).toBe('91.2%')
  })

  it('uses R2 for regression runs', () => {
    expect(primaryMetric({ task: 'regression', metrics: { r2: 0.87654 } })).toBe('R² 0.877')
  })

  it('returns an em dash when metrics are missing', () => {
    expect(primaryMetric({ task: 'classification' })).toBe('—')
    expect(primaryMetric({ task: 'regression', metrics: {} })).toBe('—')
  })
})

describe('formatDate and formatRelativeTime', () => {
  it('returns the original value when unparseable', () => {
    expect(formatDate('not-a-date')).toBe('not-a-date')
    expect(formatDate(undefined)).toBe('—')
    expect(formatRelativeTime('not-a-date')).toBe('not-a-date')
  })

  it('formats relative timestamps across units', () => {
    const now = new Date('2026-12-09T12:00:00Z').getTime()
    expect(formatRelativeTime('2026-12-09T11:59:50Z', now)).toBe('just now')
    expect(formatRelativeTime('2026-12-09T11:55:00Z', now)).toBe('5 minutes ago')
    expect(formatRelativeTime('2026-12-09T11:00:00Z', now)).toBe('1 hour ago')
    expect(formatRelativeTime('2026-12-08T12:00:00Z', now)).toBe('1 day ago')
  })
})

describe('formatDuration', () => {
  it('formats milliseconds, seconds, and minutes', () => {
    expect(formatDuration(420)).toBe('420 ms')
    expect(formatDuration(4200)).toBe('4.2 s')
    expect(formatDuration(125_000)).toBe('2m 5s')
    expect(formatDuration(null)).toBe('—')
  })
})
