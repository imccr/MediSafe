import { useState } from 'react'
import { checkInteractions } from './api'
import DrugPicker, { drugLabel } from './components/DrugPicker'
import ResultCard from './components/ResultCard'

const MAX_DRUGS = 8
const pct = (x) => `${Math.round(x * 100)}%`

function Logo() {
  return (
    <span className="mark">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2.4" strokeLinecap="round" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>
    </span>
  )
}

function Why({ r, threshold }) {
  const p = r.prediction
  const nlem = (r.drug_a.nlem ? 1 : 0) + (r.drug_b.nlem ? 1 : 0)
  return (
    <aside className="why" aria-label="Why this prediction">
      <p className="eyebrow">WHY THIS PREDICTION</p>
      <h2>{drugLabel(r.drug_a)} + {drugLabel(r.drug_b)}</h2>
      <p className="lead">The interaction type the KnowDDI model predicted for this pair, with its confidence.</p>
      <p className="plain">In plain words: {p.description}</p>

      {r.alternatives.length > 0 && (
        <>
          <p className="added-label" style={{ marginBottom: 0 }}>Other possible types</p>
          <ul className="alts">
            {r.alternatives.map((a) => (
              <li key={a.rel_id}><b>{pct(a.confidence)}</b><span>{a.description}</span></li>
            ))}
          </ul>
        </>
      )}

      <dl className="meta">
        <div><dt>Interaction type</dt><dd>#{p.rel_id}</dd></div>
        <div><dt>Confidence</dt><dd>{pct(p.confidence)} {p.confidence >= threshold ? '' : '(low)'}</dd></div>
        <div><dt>In DrugBank</dt><dd>{r.known ? (r.known_matches_prediction ? 'Yes, same type' : 'Yes, other type') : 'No'}</dd></div>
        <div><dt>Model</dt><dd>KnowDDI</dd></div>
        <div><dt>Severity</dt><dd>{r.severity.level}</dd></div>
        <div><dt>On NLEM</dt><dd>{nlem === 2 ? 'Both drugs' : nlem === 1 ? 'One drug' : 'Neither'}</dd></div>
      </dl>
    </aside>
  )
}

export default function App() {
  const [selected, setSelected] = useState([])
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [activeKey, setActiveKey] = useState(null)

  const pairs = (selected.length * (selected.length - 1)) / 2
  const keyOf = (r) => `${r.drug_a.node_id}-${r.drug_b.node_id}`

  const add = (d) => { setSelected((s) => [...s, d]); setData(null) }
  const remove = (id) => { setSelected((s) => s.filter((d) => d.node_id !== id)); setData(null) }

  const run = async () => {
    setLoading(true); setError(''); setData(null)
    try {
      const res = await checkInteractions(selected.map((d) => d.node_id))
      setData(res)
      const first = res.results.find((r) => r.significant)
      setActiveKey(first ? keyOf(first) : null)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const significant = data?.results.filter((r) => r.significant) ?? []
  const weak = data?.results.filter((r) => !r.significant) ?? []
  const byLevel = (lvl) => significant.filter((r) => r.severity.level === lvl).length
  const activeResult = significant.find((r) => keyOf(r) === activeKey) ?? significant[0]

  return (
    <>
      <header className="site-header">
        <div className="inner">
          <a className="brand" href="/"><Logo /><span className="name">MediSafe <span>Nepal</span></span></a>
          <nav className="nav">
            <a className="active" href="/">Check</a>
            <a href="#">History</a>
            <a href="#">Drug list (NLEM)</a>
            <a href="#">About</a>
            <span className="pill">For pharmacists &amp; doctors</span>
          </nav>
        </div>
      </header>

      <main className="wrap">
        {error && <div className="error" role="alert">{error}</div>}

        <div className="cols">
          <section className="col-main">
            <div className="panel">
              <h1>Check drug interactions</h1>
              <p className="sub">Add 2–{MAX_DRUGS} medicines. We check every pair and show the most dangerous first.</p>

              <DrugPicker selected={selected} onAdd={add} onRemove={remove} max={MAX_DRUGS} />

              <div className="actions">
                <button className="btn-primary" disabled={selected.length < 2 || loading} onClick={run}>
                  {loading ? `Checking ${pairs} pair${pairs > 1 ? 's' : ''}…` : `Check ${pairs || ''} pair${pairs !== 1 ? 's' : ''}`}
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
                </button>
                {selected.length >= 2 && !loading && (
                  <span className="muted">{selected.length} medicines → {pairs} pairs checked</span>
                )}
                {selected.length === 1 && <span className="muted">Add at least one more medicine.</span>}
                {selected.length > 0 && !loading && (
                  <button className="link" onClick={() => { setSelected([]); setData(null) }}>Clear all</button>
                )}
              </div>
            </div>
          </section>

          <aside className="col-side">
            <div className="card-plain">
              <h2>How it works</h2>
              <ol className="steps">
                <li><span className="n">1</span>Add the medicines on the prescription.</li>
                <li><span className="n">2</span>The model predicts the interaction type for each pair.</li>
                <li><span className="n">3</span>See severity, confidence, and why the model thinks so.</li>
              </ol>
            </div>
            <div className="disclaimer-box">
              <b>Decision support only.</b> Predictions come from a machine-learning model and can be wrong. "No interaction predicted" does not mean safe. Always use clinical judgement.
            </div>
            <p className="coverage">Covers 1,744 drugs, including Nepal's NLEM 2021 essential medicines.</p>
          </aside>
        </div>

        {data && (
          <div style={{ marginTop: 40 }}>
            <div className="results-head">
              <div>
                <p className="crumb">{selected.map(drugLabel).join(' · ')}</p>
                <h1>{data.num_pairs} pair{data.num_pairs > 1 ? 's' : ''} checked</h1>
              </div>
              <div className="sev-pills">
                <span className="sev-pill major">{byLevel('Major')} Major</span>
                <span className="sev-pill moderate">{byLevel('Moderate')} Moderate</span>
                <span className="sev-pill minor">{byLevel('Minor')} Minor</span>
                <span className="sev-pill">{weak.length} None predicted</span>
              </div>
            </div>

            {!data.severity_model_loaded && (
              <div className="disclaimer-box" style={{ marginBottom: 16 }}>
                Severity model not connected yet — severity shows as <b>Unknown</b>. Unknown never means safe.
              </div>
            )}

            <div className="cols">
              <section className="col-main results-list" aria-label="Interaction results">
                {significant.map((r) => (
                  <ResultCard
                    key={keyOf(r)}
                    r={r}
                    active={keyOf(r) === keyOf(activeResult)}
                    onSelect={() => setActiveKey(keyOf(r))}
                  />
                ))}

                {significant.length === 0 && (
                  <div className="rcard weak"><p>No significant interaction predicted above the {pct(data.threshold)} threshold. This is not a guarantee of safety.</p></div>
                )}

                {weak.length > 0 && (
                  <details className="more">
                    <summary>{weak.length} pair{weak.length > 1 ? 's' : ''}: no interaction predicted (below {pct(data.threshold)})</summary>
                    <p>{weak.map((r) => `${drugLabel(r.drug_a)} + ${drugLabel(r.drug_b)} (${pct(r.prediction.confidence)})`).join(' · ')}</p>
                  </details>
                )}
              </section>

              <div className="col-side">
                {activeResult && <Why r={activeResult} threshold={data.threshold} />}
              </div>
            </div>
          </div>
        )}
      </main>
    </>
  )
}
