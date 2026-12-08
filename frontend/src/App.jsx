import { useState } from 'react'
import { checkInteractions } from './api'
import DrugPicker, { drugLabel } from './components/DrugPicker'
import ResultCard from './components/ResultCard'

const MAX_DRUGS = 8

export default function App() {
  const [selected, setSelected] = useState([])
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const pairs = (selected.length * (selected.length - 1)) / 2

  const add = (d) => { setSelected((s) => [...s, d]); setData(null) }
  const remove = (id) => { setSelected((s) => s.filter((d) => d.node_id !== id)); setData(null) }

  const run = async () => {
    setLoading(true)
    setError('')
    setData(null)
    try {
      setData(await checkInteractions(selected.map((d) => d.node_id)))
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const significant = data?.results.filter((r) => r.significant) ?? []
  const weak = data?.results.filter((r) => !r.significant) ?? []

  return (
    <div className="page">
      <header className="top">
        <h1>MediSafe Nepal</h1>
        <p className="muted">
          Drug–drug interaction screening with a graph neural network (KnowDDI),
          covering 1,744 drugs including Nepal's NLEM 2021 essential medicines.
        </p>
      </header>

      <section className="panel">
        <DrugPicker selected={selected} onAdd={add} onRemove={remove} max={MAX_DRUGS} />
        <div className="actions">
          <button className="primary" disabled={selected.length < 2 || loading} onClick={run}>
            {loading ? `Checking ${pairs} pair${pairs > 1 ? 's' : ''}…` : 'Check interactions'}
          </button>
          {selected.length > 0 && !loading && (
            <button className="link" onClick={() => { setSelected([]); setData(null) }}>Clear</button>
          )}
          {selected.length === 1 && <span className="muted">Add at least one more medicine.</span>}
        </div>
      </section>

      {error && <div className="error" role="alert">{error}</div>}

      {data && (
        <section>
          <div className="summary">
            <strong>{data.num_pairs}</strong> pair{data.num_pairs > 1 ? 's' : ''} checked ·{' '}
            <strong>{significant.length}</strong> interaction{significant.length !== 1 ? 's' : ''} found ·{' '}
            {data.elapsed_s} s
          </div>

          {!data.severity_model_loaded && (
            <div className="note">
              Severity model not connected yet — severity is shown as <strong>Unknown</strong>.
              Unknown never means safe.
            </div>
          )}

          <div className="cards">
            {significant.map((r) => (
              <ResultCard key={`${r.drug_a.node_id}-${r.drug_b.node_id}`} r={r} />
            ))}
          </div>

          {weak.length > 0 && (
            <div className="weak">
              <h2>No significant interaction detected</h2>
              <p className="muted">
                The model's confidence was below {Math.round(data.threshold * 100)}% for these
                pairs. This is not a guarantee of safety.
              </p>
              <ul>
                {weak.map((r) => (
                  <li key={`${r.drug_a.node_id}-${r.drug_b.node_id}`}>
                    {drugLabel(r.drug_a)} + {drugLabel(r.drug_b)}{' '}
                    <span className="muted">({Math.round(r.prediction.confidence * 100)}%)</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}

      <footer className="disclaimer">
        Research prototype for academic demonstration. Predictions can be wrong and are
        not medical advice — always consult a doctor or pharmacist.
      </footer>
    </div>
  )
}
