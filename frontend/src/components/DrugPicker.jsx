import { useEffect, useRef, useState } from 'react'
import { searchDrugs } from '../api'

export const drugLabel = (d) =>
  d.nlem_name && d.nlem_name.toLowerCase() !== d.name.toLowerCase()
    ? `${d.nlem_name} (${d.name})`
    : d.name

export default function DrugPicker({ selected, onAdd, onRemove, max }) {
  const [query, setQuery] = useState('')
  const [options, setOptions] = useState([])
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const boxRef = useRef(null)
  const full = selected.length >= max

  useEffect(() => {
    if (!query.trim()) { setOptions([]); return }
    const id = setTimeout(() => {
      searchDrugs(query)
        .then((list) => {
          const chosen = new Set(selected.map((d) => d.node_id))
          setOptions(list.filter((d) => !chosen.has(d.node_id)))
          setActive(0)
          setOpen(true)
        })
        .catch(() => setOptions([]))
    }, 150)
    return () => clearTimeout(id)
  }, [query, selected])

  useEffect(() => {
    const close = (e) => { if (!boxRef.current?.contains(e.target)) setOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const choose = (d) => {
    onAdd(d)
    setQuery('')
    setOptions([])
    setOpen(false)
  }

  const onKey = (e) => {
    if (!open || !options.length) return
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => (a + 1) % options.length) }
    if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => (a - 1 + options.length) % options.length) }
    if (e.key === 'Enter') { e.preventDefault(); choose(options[active]) }
    if (e.key === 'Escape') setOpen(false)
  }

  return (
    <div ref={boxRef}>
      <label className="field-label" htmlFor="drug-search">Medicine name (generic or brand)</label>

      <div className="search">
        <div className={`search-box${full ? ' full' : ''}`}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#4A5763" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
            <circle cx="11" cy="11" r="7" /><path d="M20 20l-3.5-3.5" />
          </svg>
          <input
            id="drug-search"
            type="text"
            autoComplete="off"
            placeholder={full ? `Maximum ${max} medicines` : 'Type a medicine, e.g. Paracetamol, Warfarin…'}
            value={query}
            disabled={full}
            onChange={(e) => setQuery(e.target.value)}
            onFocus={() => options.length && setOpen(true)}
            onKeyDown={onKey}
          />
          <span className="hint">Enter to add</span>
        </div>
        {open && (
          <ul className="options" role="listbox">
            {options.length === 0 && <li className="empty">No matching medicine in the graph</li>}
            {options.map((d, i) => (
              <li
                key={d.node_id}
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

      {selected.length > 0 && (
        <>
          <p className="added-label">Added ({selected.length}/{max})</p>
          <div className="chips">
            {selected.map((d) => (
              <span key={d.node_id} className="chip">
                {d.nlem && <span className="flag">NLEM</span>}
                {drugLabel(d)}
                <button aria-label={`Remove ${d.name}`} onClick={() => onRemove(d.node_id)}>
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#3D4B57" strokeWidth="2.4" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
                </button>
              </span>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
