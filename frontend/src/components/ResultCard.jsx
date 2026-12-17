import { drugLabel } from './DrugPicker'

const pct = (x) => `${Math.round(x * 100)}%`

export default function ResultCard({ r, active, onSelect }) {
  const level = r.severity.level
  const p = r.prediction

  return (
    <article
      className={`rcard${active ? ' active' : ''}`}
      onClick={onSelect}
    >
      <div className="rcard-head">
        <h2>{drugLabel(r.drug_a)} + {drugLabel(r.drug_b)}</h2>
        <span className={`badge ${level.toLowerCase()}`}>
          {level === 'Unknown' ? 'SEVERITY ?' : level.toUpperCase()}
        </span>
      </div>

      <p className="desc">{p.description}</p>

      {r.known && (
        <div className={`known-box${r.known_matches_prediction ? '' : ' warn'}`}>
          {r.known_matches_prediction
            ? '✓ Known interaction in DrugBank.'
            : `DrugBank lists a different type: ${r.known.description}`}
        </div>
      )}

      <div className="conf">
        <span>Model confidence</span>
        <span className="bar"><span style={{ width: pct(p.confidence) }} /></span>
        <b>{pct(p.confidence)}</b>
        {active
          ? <span className="why-active">Showing why →</span>
          : <button className="why-btn" onClick={(e) => { e.stopPropagation(); onSelect() }}>Why?</button>}
      </div>
    </article>
  )
}
