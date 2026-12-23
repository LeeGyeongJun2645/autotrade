const BASE = import.meta.env.VITE_API_URL ?? ''

// 관리자 API 키 — localStorage에 저장 (최초 1회 설정)
const getAdminKey = () => localStorage.getItem('admin_api_key') ?? ''

async function req(method, path, body) {
  const headers = {}
  if (body) headers['Content-Type'] = 'application/json'
  const key = getAdminKey()
  if (key) headers['X-Admin-Token'] = key

  const res = await fetch(BASE + path, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    let detail = res.statusText
    try { const err = await res.json(); detail = err.detail ?? detail } catch {}
    throw new Error(detail)
  }
  if (res.status === 204) return null
  return res.json()
}

export const api = {
  get: (path) => req('GET', path),
  post: (path, body) => req('POST', path, body),
  delete: (path) => req('DELETE', path),
  streamUrl: (path) => BASE + path,
  setAdminKey: (key) => localStorage.setItem('admin_api_key', key),
  getAdminKey,
}
