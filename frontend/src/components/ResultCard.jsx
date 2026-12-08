import { useState } from 'react'
import { drugLabel } from './DrugPicker'

const pct = (x) => `${Math.round(x * 100)}%`

export default function ResultCard({ r }) {
  const [more, setMore] = useState(false)
  const level = r.severity.level
  const p = r.prediction

  return (
    <article className={`card sev-${level.toLowerCase()}`}>
      <header className="card-head">
        <h3>
          {drugLabel(r.drug_a)} <span className="plus">+</span> {drugLabel(r.drug_b)}
        </h3>
        <span className={`badge sev-${level.toLowerCase()}`}>
          {level === 'Unknown' ? 'Severity: Unknown' : level}
        </span>
      </header>

      <p className="desc">{p.description}</p>

      <div className="conf">
        <span className="muted">Model confidence</span>
        <div className="bar"><div style={{ width: pct(p.confidence) }} /></div>
        <strong>{pct(p.confidence)}</strong>
      </div>

      <div className="tags">
        {r.known ? (
          <span className={`tag ${r.known_matches_prediction ? 'ok' : 'warn'}`}>
            {r.known_matches_prediction
              ? '✓ Known interaction in DrugBank'
              : 'Known in DrugBank with a different type'}
          </span>
        ) : (
          <span className="tag pred">Predicted by the model (not in DrugBank)</span>
        )}
        {r.severity.probability != null && (
          <span className="tag">Severity probability {pct(r.severity.probability)}</span>
        )}
      </div>

      {r.known && !r.known_matches_prediction && (
        <p className="known">DrugBank: {r.known.description}</p>
      )}

      {r.alternatives.length > 0 && (
        <button className="link" onClick={() => setMore(!more)}>
          {more ? 'Hide' : 'Show'} other possible interaction types
        </button>
      )}
      {more && (
        <ul className="alts">
          {r.alternatives.map((a) => (
            <li key={a.rel_id}><strong>{pct(a.confidence)}</strong> {a.description}</li>
          ))}
        </ul>
      )}
    </article>
  )
}
