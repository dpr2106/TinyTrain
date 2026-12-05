import { useCallback, useEffect, useState, type JSX } from 'react'

type Json = Record<string, any>

interface ProgressState {
  phase: string
  progress: number
  message?: string
}

function Metric({ label, value }: { label: string; value: unknown }): JSX.Element {
  const numeric = typeof value === 'number' ? value.toFixed(3) : '—'
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{numeric}</strong>
    </div>
  )
}

export default function App(): JSX.Element {
  const [status, setStatus] = useState<Json | null>(null)
  const [handshake, setHandshake] = useState<Json | null>(null)
  const [progress, setProgress] = useState<ProgressState | null>(null)
  const [result, setResult] = useState<Json | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [running, setRunning] = useState(false)

  useEffect(() => {
    const offStatus = window.tinytrain.onStatus((value) => setStatus(value as Json))
    const offEvent = window.tinytrain.onEvent((value) => {
      const event = value as { method: string; params: ProgressState }
      if (event.method === 'training.progress') {
        setProgress(event.params)
      }
    })
    window.tinytrain
      .handshake()
      .then((value) => setHandshake(value as Json))
      .catch((err: unknown) => setError(String(err)))
    return () => {
      offStatus()
      offEvent()
    }
  }, [])

  const runDemo = useCallback(async () => {
    setRunning(true)
    setError(null)
    setResult(null)
    setProgress(null)
    try {
      const value = await window.tinytrain.trainDemo()
      setResult(value as Json)
    } catch (err) {
      setError(String(err))
    } finally {
      setRunning(false)
    }
  }, [])

  const metrics = (result?.['metrics'] as Json | undefined) ?? undefined
  const state = status?.['state'] ? String(status['state']) : 'connecting…'

  return (
    <div className="app">
      <header className="hero">
        <h1>TinyTrain</h1>
        <p>Offline CPU training for tabular data — M0 vertical slice</p>
      </header>

      <section className="card">
        <h2>Engine</h2>
        <p>
          Status: <strong>{state}</strong>
        </p>
        {handshake && (
          <p className="muted">
            engine v{String(handshake['engineVersion'])} · protocol v
            {String(handshake['protocolVersion'])}
          </p>
        )}
      </section>

      <section className="card">
        <h2>Demo run</h2>
        <p className="muted">
          Trains Logistic Regression on the bundled Iris dataset and returns held-out metrics.
        </p>
        <button onClick={runDemo} disabled={running || !handshake}>
          {running ? 'Training…' : 'Run demo training'}
        </button>

        {progress && (
          <>
            <div className="progress" aria-label="training progress">
              <div
                className="bar"
                style={{ width: `${Math.round(Math.max(0, Math.min(1, progress.progress)) * 100)}%` }}
              />
            </div>
            <p className="muted">
              {progress.phase} — {progress.message ?? ''}
            </p>
          </>
        )}

        {error && <p className="error">{error}</p>}

        {metrics && (
          <>
            <div className="metrics">
              <Metric label="Accuracy" value={metrics['accuracy']} />
              <Metric label="Balanced acc." value={metrics['balancedAccuracy']} />
              <Metric label="Macro F1" value={metrics['f1Macro']} />
            </div>
            {result && (
              <p className="muted">
                {String(result['modelLabel'])} · {String(result['rows']?.['train'])} train /{' '}
                {String(result['rows']?.['test'])} test
              </p>
            )}
          </>
        )}
      </section>
    </div>
  )
}
