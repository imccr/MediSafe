import { drugLabel } from './DrugPicker'

const pct = (x) => `${Math.round(x * 100)}%`

export default function ResultCard({ r, modelLoaded }) {
  const level = r.severity.level
  const p = r.prediction
  const severityTitle = r.severity.source === 'template'
    ? 'Typical DDInter severity for this interaction type, not pair-specific'
    : undefined

  return (
    <tr>
      <th scope="row" className="pair-cell">
        <span>{drugLabel(r.drug_a)}</span>
        <span className="pair-plus" aria-hidden="true">+</span>
        <span>{drugLabel(r.drug_b)}</span>
      </th>
      <td data-label="Severity">
        <span
          className={`badge ${level.toLowerCase()}`}
          title={severityTitle}
        >
          {level}{r.severity.source === 'template' ? '*' : ''}
        </span>
      </td>
      <td data-label="Interaction" className="interaction-cell">
        {modelLoaded
          ? <><span className="interaction-prefix">Predicted: </span>{p.description} <span className="score-cell">({pct(p.confidence)})</span></>
          : <span className="cell-na">—</span>}
      </td>
    </tr>
  )
}
