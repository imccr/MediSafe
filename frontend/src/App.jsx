import { useEffect, useState } from 'react'
import { checkInteractions } from './api'
import DrugPicker, { drugLabel } from './components/DrugPicker'
import HistoryPage from './components/HistoryPage'
import InfoPage from './components/InfoPage'
import NlemPage from './components/NlemPage'
import ResultCard from './components/ResultCard'

const MAX_DRUGS = 8
const pct = (x) => `${Math.round(x * 100)}%`
const PAGE_ROUTES = new Set(['checker', 'history', 'drug-list', 'about'])

function currentPage() {
  const route = window.location.hash.slice(1)
  if (['how-it-works', 'data-coverage', 'use-limits'].includes(route)) return 'about'
  return PAGE_ROUTES.has(route) ? route : 'checker'
}

function savedTheme() {
  return window.localStorage.getItem('medisafe-theme') === 'dark' ? 'dark' : 'light'
}

function pageTitle(page) {
  const titles = {
    checker: 'MediSafe Nepal — Drug Interaction Checker',
    history: 'Check History — MediSafe Nepal',
    'drug-list': 'NLEM Drug List — MediSafe Nepal',
    about: 'About MediSafe Nepal',
  }
  return titles[page]
}

function Logo() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 32 32" fill="none">
        <path d="M16 4.5 26 8v7.1c0 6.1-4.1 10.1-10 12.4C10.1 25.2 6 21.2 6 15.1V8l10-3.5Z" stroke="currentColor" strokeWidth="1.8" />
        <path d="M16 10v12M10 16h12" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
      </svg>
    </span>
  )
}

function SafetyNote() {
  return (
    <div className="safety-note" role="note">
      <span className="safety-icon" aria-hidden="true">!</span>
      <p><b>Model-generated information only.</b> Predictions can be wrong. “No significant interaction detected” is not a guarantee of safety; confirm with a qualified clinician or pharmacist.</p>
    </div>
  )
}

export default function App() {
  const [page, setPage] = useState(currentPage)
  const [theme, setTheme] = useState(savedTheme)
  const [selected, setSelected] = useState([])
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [history, setHistory] = useState([])

  useEffect(() => {
    const syncPage = () => setPage(currentPage())
    window.addEventListener('hashchange', syncPage)
    return () => window.removeEventListener('hashchange', syncPage)
  }, [])

  useEffect(() => {
    document.title = pageTitle(page)
  }, [page])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    window.localStorage.setItem('medisafe-theme', theme)
  }, [theme])

  const pairs = (selected.length * (selected.length - 1)) / 2
  const keyOf = (r) => `${r.drug_a.node_id}-${r.drug_b.node_id}`

  const add = (d) => {
    if (loading) return
    setSelected((s) => s.length >= MAX_DRUGS || s.some((drug) => drug.node_id === d.node_id) ? s : [...s, d])
    setData(null)
  }
  const remove = (id) => {
    if (loading) return
    setSelected((s) => s.filter((d) => d.node_id !== id))
    setData(null)
  }

  const run = async () => {
    const checkedSelection = [...selected]
    setLoading(true)
    setError('')
    setData(null)
    try {
      const res = await checkInteractions(checkedSelection.map((d) => d.node_id))
      setData(res)
      const timestamp = Date.now()
      setHistory((entries) => [{ id: timestamp, timestamp, selected: checkedSelection, data: res }, ...entries].slice(0, 20))
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const viewHistoryEntry = (entry) => {
    if (loading) return
    setSelected(entry.selected)
    setData(entry.data)
    window.location.hash = '#checker'
  }

  const significant = data?.results.filter((r) => r.significant) ?? []
  const weak = data?.results.filter((r) => !r.significant) ?? []
  const showModel = data?.interaction_model_loaded !== false

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="header-inner">
          <a className="brand" href="#checker" aria-label="MediSafe Nepal home">
            <Logo />
            <span className="brand-copy"><b>MediSafe</b><span>Nepal</span></span>
          </a>
          <nav className="header-nav" aria-label="Main navigation">
            <a className={page === 'checker' ? 'nav-current' : ''} aria-current={page === 'checker' ? 'page' : undefined} href="#checker">Check interactions</a>
            <a className={page === 'history' ? 'nav-current' : ''} aria-current={page === 'history' ? 'page' : undefined} href="#history">History</a>
            <a className={page === 'drug-list' ? 'nav-current' : ''} aria-current={page === 'drug-list' ? 'page' : undefined} href="#drug-list">Drug list (NLEM)</a>
            <a className={page === 'about' ? 'nav-current' : ''} aria-current={page === 'about' ? 'page' : undefined} href="#about">About</a>
          </nav>
          <button
            className="theme-toggle"
            type="button"
            aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            title={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            onClick={() => setTheme((value) => value === 'light' ? 'dark' : 'light')}
          >
            <svg className="theme-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              {theme === 'light'
                ? <path d="M20.2 15.1A8.3 8.3 0 0 1 8.9 3.8 8.5 8.5 0 1 0 20.2 15.1Z" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
                : <><circle cx="12" cy="12" r="4" stroke="currentColor" strokeWidth="1.8" /><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></>}
            </svg>
          </button>
        </div>
      </header>

      <main className="page-wrap">
        {page === 'checker' ? (
          <>
            {error && <div className="error-banner" role="alert">{error}</div>}

        <div className="workspace-grid">
          <div className="main-column">
            <section className="checker-panel" id="checker" aria-labelledby="checker-title">
              <p className="eyebrow">INTERACTION CHECKER</p>
              <div className="panel-heading">
                <h1 id="checker-title">Add medicines</h1>
                <span className="selection-count">{selected.length}/{MAX_DRUGS}</span>
              </div>

              <DrugPicker selected={selected} onAdd={add} onRemove={remove} max={MAX_DRUGS} busy={loading} />

              <div className="checker-footer">
                <div className="pair-estimate" aria-live="polite">
                  {selected.length >= 2
                    ? <span><b>{pairs}</b> {pairs === 1 ? 'pair' : 'pairs'} to review</span>
                    : <span>{selected.length === 1 ? 'Add one more medicine to continue' : 'Select at least two medicines'}</span>}
                </div>
                <div className="checker-actions">
                  {selected.length > 0 && !loading && (
                    <button className="button-quiet" onClick={() => { setSelected([]); setData(null)}}>Clear selection</button>
                  )}
                  <button className="button-primary" disabled={selected.length < 2 || loading} onClick={run}>
                    {loading ? <><span className="spinner" aria-hidden="true" />Checking {pairs} {pairs === 1 ? 'pair' : 'pairs'}</> : 'Check interactions'}
                  </button>
                </div>
              </div>
            </section>
            <SafetyNote />
          </div>

          <section className="results-section" aria-labelledby="results-title" aria-live="polite" aria-busy={loading}>
            {data ? (
              <>
            <div className="results-heading">
              <div>
                <h2 id="results-title">{data.num_pairs} {data.num_pairs === 1 ? 'pair' : 'pairs'} checked</h2>
                <p className="results-subtitle">{selected.map(drugLabel).join(' · ')}</p>
              </div>
            </div>

            {!data.severity_model_loaded && (
              <div className="model-note" role="status">
                <span aria-hidden="true">i</span>
                <p><b>Severity is not available in this build.</b> An interaction label is not a severity rating. “Unknown” must not be interpreted as low risk or safe.</p>
              </div>
            )}
            {!data.interaction_model_loaded && (
              <div className="model-note" role="status">
                <span aria-hidden="true">i</span>
                <p><b>Severity-only preview.</b> The interaction-type model is not loaded, so pair-specific interaction descriptions are unavailable.</p>
              </div>
            )}

            <div className="results-grid">
              <div className="results-list">
                {significant.length > 0 && (
                  <table className="result-table">
                    <caption className="sr-only">Interaction results, most severe first</caption>
                    <thead>
                      <tr>
                        <th scope="col">Medicine pair</th>
                        <th scope="col">Severity</th>
                        <th scope="col">Interaction</th>
                      </tr>
                    </thead>
                    <tbody>
                      {significant.map((r) => <ResultCard key={keyOf(r)} r={r} modelLoaded={showModel} />)}
                    </tbody>
                  </table>
                )}

                {significant.length === 0 && (
                  <div className="empty-results">
                    <h3>No pair exceeded the current display threshold</h3>
                    <p>This does not establish that the combination is safe. Consider checking a trusted clinical reference.</p>
                  </div>
                )}

                {weak.length > 0 && (
                  <details className="below-threshold">
                    <summary>{weak.length} {weak.length === 1 ? 'pair' : 'pairs'} below {pct(data.threshold)} threshold</summary>
                    <ul>
                      {weak.map((r) => (
                        <li key={keyOf(r)}>
                          <span>{drugLabel(r.drug_a)} <span aria-hidden="true">+</span> {drugLabel(r.drug_b)}</span>
                          <b>{pct(r.prediction.confidence)}</b>
                        </li>
                      ))}
                    </ul>
                    <p>Below threshold means not surfaced as a significant prediction; it does not mean safe.</p>
                  </details>
                )}
              </div>
            </div>
              </>
            ) : (
              <div className="review-empty">
                <h2 id="results-title">Pair review</h2>
                <div className="review-placeholder">
                  {loading
                    ? <><span className="spinner" aria-hidden="true" /><p>Checking {pairs} {pairs === 1 ? 'pair' : 'pairs'}…</p></>
                    : <><svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><circle cx="9" cy="12" r="5" /><circle cx="15" cy="12" r="5" /></svg><p><b>No results yet</b>Add two or more medicines, then run a check.</p></>}
                </div>
              </div>
            )}
          </section>
        </div>
          </>
        ) : page === 'history' ? (
          <HistoryPage entries={history} onView={viewHistoryEntry} onClear={() => setHistory([])} busy={loading} />
        ) : page === 'drug-list' ? (
          <NlemPage selected={selected} max={MAX_DRUGS} onAdd={add} onRemove={remove} busy={loading} />
        ) : <InfoPage />}
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <a className="brand footer-brand" href="#checker"><Logo /><span className="brand-copy"><b>MediSafe</b><span>Nepal</span></span></a>
          <p>© 2026 MediSafe Nepal</p>
        </div>
      </footer>
    </div>
  )
}
