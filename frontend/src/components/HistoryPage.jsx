import { drugLabel } from './DrugPicker'

export default function HistoryPage({ entries, onView, onClear, busy }) {
  return (
    <section className="utility-page" aria-labelledby="history-title">
      <div className="info-heading">
        <p className="eyebrow">THIS SESSION</p>
        <h1 id="history-title">Check history</h1>
        <p>Recent checks stay in this tab only and are cleared when you reload or close it.</p>
      </div>

      {entries.length > 0 ? (
        <>
          <div className="utility-toolbar">
            <p>{entries.length} {entries.length === 1 ? 'check' : 'checks'} in this session</p>
            <button className="button-quiet" type="button" onClick={onClear}>Clear history</button>
          </div>
          <ol className="history-list">
            {entries.map((entry) => (
              <li className="history-item" key={entry.id}>
                <div>
                  <p className="history-time">{new Date(entry.timestamp).toLocaleString()}</p>
                  <h2>{entry.selected.map(drugLabel).join(' · ')}</h2>
                  <p className="history-pairs">{entry.data.num_pairs} {entry.data.num_pairs === 1 ? 'pair' : 'pairs'} checked</p>
                </div>
                <button className="button-quiet" type="button" disabled={busy} onClick={() => onView(entry)}>View results <span aria-hidden="true">→</span></button>
              </li>
            ))}
          </ol>
        </>
      ) : (
        <div className="utility-empty">
          <h2>No checks in this session</h2>
          <p>Completed checks will appear here until this tab is closed or reloaded.</p>
          <a className="button-primary" href="#checker">Start a check <span aria-hidden="true">→</span></a>
        </div>
      )}
    </section>
  )
}
