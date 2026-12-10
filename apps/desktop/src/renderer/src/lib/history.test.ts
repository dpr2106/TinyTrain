import { describe, expect, it } from 'vitest'

import {
  artifactPath,
  brier,
  compareSortValues,
  cvMean,
  metricValue,
  type HistoryRun
} from './history'

const classification: HistoryRun = {
  createdAt: '2026-01-01T00:00:00+00:00',
  model: 'logistic_regression',
  modelLabel: 'Logistic Regression',
  task: 'classification',
  timingMs: 120,
  metrics: { accuracy: 0.9, brierScore: 0.08 },
  crossValidation: { mean: 0.88 },
  artifacts: { bundleDir: '/bundles/run-1' }
}

const regression: HistoryRun = {
  createdAt: '2026-01-02T00:00:00+00:00',
  model: 'ridge_regression',
  task: 'regression',
  timingMs: 80,
  metrics: { r2: 0.7 }
}

describe('history helpers', () => {
  it('reads the primary metric per task', () => {
    expect(metricValue(classification)).toBe(0.9)
    expect(metricValue(regression)).toBe(0.7)
    expect(metricValue({})).toBeNull()
  })

  it('reads cv mean and brier score', () => {
    expect(cvMean(classification)).toBe(0.88)
    expect(cvMean(regression)).toBeNull()
    expect(brier(classification)).toBe(0.08)
    expect(brier(regression)).toBeNull()
  })

  it('finds an artifact path', () => {
    expect(artifactPath(classification)).toBe('/bundles/run-1')
    expect(artifactPath(regression)).toBeNull()
  })

  it('sorts runs by the requested key', () => {
    expect(compareSortValues(classification, regression, 'createdAt')).toBeLessThan(0)
    expect(compareSortValues(classification, regression, 'timing')).toBeGreaterThan(0)
    expect(compareSortValues(classification, regression, 'metric')).toBeGreaterThan(0)
    expect(compareSortValues(classification, regression, 'model')).toBeLessThan(0)
  })
})
