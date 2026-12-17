import { useEffect, useState } from 'react'
import { listNlemDrugs } from '../api'

const PAGE_SIZE = 20

export default function NlemPage({ selected, max, onAdd, onRemove, busy }) {
  const [drugs, setDrugs] = useState([])
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)

  useEffect(() => {
    let active = true
    setLoading(true)
    setError('')
    listNlemDrugs()
      .then((result) => {
        if (!Array.isArray(result)) throw new Error('The NLEM list response was not a list.')
        if (active) setDrugs(result)
      })
      .catch((e) => {
        if (active) setError(e.message)
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => { active = false }
  }, [reload])

  const search = query.trim().toLocaleLowerCase()
  const matches = drugs.filter((drug) =>
    [drug.nlem_name, drug.name, drug.drugbank_id]
      .filter(Boolean)
      .some((value) => value.toLocaleLowerCase().includes(search)))
  const pageCount = Math.max(1, Math.ceil(matches.length / PAGE_SIZE))
  const currentPage = Math.min(page, pageCount)
  const pageStart = (currentPage - 1) * PAGE_SIZE
  const visibleDrugs = matches.slice(pageStart, pageStart + PAGE_SIZE)
  const selectedIds = new Set(selected.map((drug) => drug.node_id))

  return (
    <section className="utility-page" aria-labelledby="nlem-title">
      <div className="info-heading">
        <p className="eyebrow">MEDICINE DIRECTORY</p>
        <h1 id="nlem-title">Nepal essential medicines</h1>
        <p>Search NLEM 2021 names and add available medicines to your check. Entries outside the current graph are shown but cannot be checked.</p>
      </div>

      <div className="directory-toolbar">
        <label className="field-label" htmlFor="nlem-search">Search NLEM medicines</label>
        <input
          id="nlem-search"
          className="directory-search"
          type="search"
          value={query}
          onChange={(event) => {
            setQuery(event.target.value)
            setPage(1)
          }}
          placeholder="NLEM name, generic name, or DrugBank ID"
        />
        <div className="utility-toolbar" aria-live="polite">
          <p>{loading ? 'Loading medicines…' : search ? `${matches.length} ${matches.length === 1 ? 'match' : 'matches'}` : `${drugs.length} NLEM entries`}</p>
          <span className="selection-count">{selected.length}/{max} selected</span>
          {selected.length > 0 && <a className="button-primary" href="#checker">Open checker <span aria-hidden="true">→</span></a>}
        </div>
      </div>

      {error && (
        <div className="error-banner nlem-error" role="alert">
          <span>{error}</span>
          <button className="button-quiet" type="button" onClick={() => setReload((value) => value + 1)}>Retry</button>
        </div>
      )}

      {!loading && !error && matches.length === 0 && (
        <div className="utility-empty" role="status">
          <h2>{query ? 'No matching medicines' : 'No mapped medicines available'}</h2>
          <p>{query ? 'Try another NLEM name, generic name, or DrugBank ID.' : 'The NLEM catalogue could not be loaded.'}</p>
        </div>
      )}

      {!loading && !error && matches.length > 0 && (
        <>
          <ul className="nlem-list">
            {visibleDrugs.map((drug) => {
              const available = Number.isInteger(drug.node_id)
              const isSelected = available && selectedIds.has(drug.node_id)
              const atLimit = selected.length >= max
              return (
                <li className="nlem-item" key={`${drug.drugbank_id}-${drug.nlem_name}`}>
                  <div className="nlem-copy">
                    <h2>{drug.nlem_name || drug.name}</h2>
                    <p>{drug.name}{drug.drugbank_id ? ` · ${drug.drugbank_id}` : ''}</p>
                  </div>
                  <button
                    className={isSelected ? 'button-quiet nlem-remove' : 'button-quiet'}
                    type="button"
                    disabled={busy || !available || (!isSelected && atLimit)}
                    aria-label={!available ? `${drug.nlem_name || drug.name} is not available in the interaction graph` : isSelected ? `Remove ${drug.nlem_name || drug.name} from checker` : `Add ${drug.nlem_name || drug.name} to checker`}
                    onClick={() => isSelected ? onRemove(drug.node_id) : onAdd(drug)}
                  >
                    {!available ? 'Not in graph' : isSelected ? 'Remove' : atLimit ? 'Limit reached' : 'Add to check'}
                  </button>
                </li>
              )
            })}
          </ul>
          <nav className="pagination" aria-label="Drug list pages">
            <p>Showing {pageStart + 1}–{Math.min(pageStart + PAGE_SIZE, matches.length)} of {matches.length}</p>
            <div className="pagination-actions">
              <button
                className="button-quiet"
                type="button"
                disabled={currentPage === 1}
                onClick={() => setPage((value) => Math.max(1, value - 1))}
              >
                Previous
              </button>
              <span aria-live="polite">Page {currentPage} of {pageCount}</span>
              <button
                className="button-quiet"
                type="button"
                disabled={currentPage === pageCount}
                onClick={() => setPage((value) => Math.min(pageCount, value + 1))}
              >
                Next
              </button>
            </div>
          </nav>
        </>
      )}
    </section>
  )
}
