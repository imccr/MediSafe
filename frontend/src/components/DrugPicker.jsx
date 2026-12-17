import { useEffect, useRef, useState } from 'react'
import { searchDrugs } from '../api'

export const drugLabel = (d) =>
  d.nlem_name && d.nlem_name.toLowerCase() !== d.name.toLowerCase()
    ? `${d.nlem_name} (${d.name})`
    : d.name

export default function DrugPicker({ selected, onAdd, onRemove, max, busy = false }) {
  const [query, setQuery] = useState('')
  const [options, setOptions] = useState([])
  const [searchError, setSearchError] = useState('')
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const boxRef = useRef(null)
  const full = selected.length >= max

  useEffect(() => {
    if (!query.trim()) { setOptions([]); setSearchError(''); return }
    let cancelled = false
    const id = setTimeout(() => {
      searchDrugs(query)
        .then((list) => {
          if (cancelled) return
          const chosen = new Set(selected.map((d) => d.node_id))
          setOptions(list.filter((d) => !chosen.has(d.node_id)))
          setSearchError('')
          setActive(0)
          setOpen(true)
        })
        .catch((e) => {
          if (cancelled) return
          setOptions([])
          setSearchError(`Medicine search is unavailable: ${e.message}`)
        })
    }, 150)
    return () => { cancelled = true; clearTimeout(id) }
  }, [query, selected])

  useEffect(() => {
    const close = (e) => { if (!boxRef.current?.contains(e.target)) setOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const choose = (d) => {
    if (busy) return
    onAdd(d)
    setQuery('')
    setOptions([])
    setOpen(false)
  }

  const onKey = (e) => {
    if (busy || !open || !options.length) return
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => (a + 1) % options.length) }
    if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => (a - 1 + options.length) % options.length) }
    if (e.key === 'Enter') { e.preventDefault(); choose(options[active]) }
    if (e.key === 'Escape') setOpen(false)
  }

  useEffect(() => {
    if (busy) setOpen(false)
  }, [busy])

  return (
    <div ref={boxRef}>
      <div className="search">
        <div className={`search-box${full ? ' full' : ''}`}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
            <circle cx="11" cy="11" r="7" /><path d="M20 20l-3.5-3.5" />
          </svg>
          <input
            id="drug-search"
            aria-label="Medicine name (generic or brand)"
            type="text"
            autoComplete="off"
            placeholder={busy ? 'Check in progress' : full ? `Maximum ${max} medicines` : 'e.g. Paracetamol'}
            value={query}
            disabled={full || busy}
            role="combobox"
            aria-autocomplete="list"
            aria-expanded={open && !busy}
            aria-controls="drug-options"
            aria-activedescendant={open && options[active] ? `drug-option-${options[active].node_id}` : undefined}
            onChange={(e) => setQuery(e.target.value)}
            onFocus={() => options.length && setOpen(true)}
            onKeyDown={onKey}
          />
        </div>
        {open && !busy && (
          <ul className="options" id="drug-options" role="listbox" aria-label="Matching medicines">
            {options.length === 0 && <li className="empty">No matching medicine in the graph</li>}
            {options.map((d, i) => (
              <li
                key={d.node_id}
                id={`drug-option-${d.node_id}`}
                role="option"
                aria-selected={i === active}
                className={i === active ? 'active' : ''}
                onMouseEnter={() => setActive(i)}
                onMouseDown={(e) => { e.preventDefault(); choose(d) }}
              >
                <span>{drugLabel(d)}</span>
                <span className="opt-meta">
                  {d.nlem ? <span className="flag">NLEM</span> : <span>DrugBank</span>}
                  <span className="muted">{d.drugbank_id}</span>
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>

      {searchError && <p className="search-error" role="alert">{searchError}</p>}

      {selected.length > 0 && (
        <>
          <p className="added-label">Added ({selected.length}/{max})</p>
          <ol className="medicine-list">
            {selected.map((d) => (
              <li key={d.node_id} className="medicine-row">
                <div><span className="medicine-name">{drugLabel(d)}</span><span className="medicine-meta">{d.drugbank_id}{d.nlem ? ' · NLEM' : ''}</span></div>
                <button aria-label={`Remove ${d.name}`} disabled={busy} onClick={() => onRemove(d.node_id)}>
                  Remove
                </button>
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  )
}
