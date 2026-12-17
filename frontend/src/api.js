const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

async function request(url, options) {
  const res = await fetch(`${API_BASE}${url}`, options)
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`)
  return body
}

export const searchDrugs = (q) =>
  request(`/api/drugs?q=${encodeURIComponent(q)}&limit=12`)

export const listNlemDrugs = () =>
  request('/api/drugs/nlem')

export const checkInteractions = (nodeIds) =>
  request('/api/check', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ node_ids: nodeIds }),
  })
