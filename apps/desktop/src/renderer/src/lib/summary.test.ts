import { describe, expect, it } from 'vitest'

import { buildMetricsExport, buildRunSummary } from './summary'

const classification = {
  jobId: 'job-1',
  task: 'classification',
  model: 'logistic_regression',
  modelLabel: 'Logistic Regression',
  target: 'species',
  rows: { total: 150, train: 120, test: 30 },
  seed: 7,
  timingMs: 1450,
  metrics: { accuracy: 0.95, f1Macro: 0.94, rocAuc: 0.99, brierScore: 0.05 },
  crossValidation: { folds: 5, mean: 0.93, std: 0.02 },
  tuning: { bestScore: 0.94, bestParams: { C: 1 } },
  artifacts: { bundleDir: '/bundles/job-1', reportPath: '/bundles/job-1/report.html' }
}

const regression = {
  jobId: 'job-2',
  task: 'regression',
  model: 'ridge_regression',
  target: 'price',
  metrics: { r2: 0.81, rmse: 2.5, mae: 1.8 }
}

describe('summary helpers', () => {
  it('summarizes a classification run', () => {
    const summary = buildRunSummary(classification)
    expect(summary).toContain('Job: job-1')
    expect(summary).toContain('Model: Logistic Regression')
    expect(summary).toContain('Accuracy: 95.0%')
    expect(summary).toContain('Cross-validation (5-fold): 0.930 ± 0.020')
    expect(summary).toContain('Bundle: /bundles/job-1')
  })

  it('summarizes a regression run with R² and errors', () => {
    const summary = buildRunSummary(regression)
    expect(summary).toContain('R²: 0.810')
    expect(summary).toContain('RMSE: 2.500')
    expect(summary).not.toContain('Accuracy')
  })

  it('exports only known metric fields as JSON', () => {
    const exported = JSON.parse(buildMetricsExport(classification))
    expect(exported.jobId).toBe('job-1')
    expect(exported.metrics.accuracy).toBe(0.95)
    expect(exported.rows.train).toBe(120)
    expect(exported.unknown).toBeUndefined()
  })

  it('handles a result with no metrics gracefully', () => {
    const summary = buildRunSummary({ jobId: 'job-3' })
    expect(summary).toContain('Job: job-3')
    expect(summary).not.toContain('Metrics')
  })
})
