import { useState, useEffect } from 'react'
import { api } from './api.js'
import { useSSE } from './hooks/useSSE.js'
import Dashboard from './components/Dashboard.jsx'
import StrategyControl from './components/StrategyControl.jsx'
import TradeHistory from './components/TradeHistory.jsx'
import ChartView from './components/ChartView.jsx'

const TABS = [
  { id: 'dashboard', label: '대시보드' },
  { id: 'chart',     label: '차트·시뮬' },
  { id: 'strategy',  label: '전략 관리' },
  { id: 'backtest',  label: '백테스트' },
]

function AdminKeyModal({ onClose }) {
  const [val, setVal] = useState(api.getAdminKey())
  const save = () => { api.setAdminKey(val); onClose() }
  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50" onClick={onClose}>
      <div className="bg-gray-800 border border-gray-700 rounded-xl p-6 w-96" onClick={e => e.stopPropagation()}>
        <h3 className="font-semibold mb-3">관리자 API 키 설정</h3>
        <input
          className="w-full bg-gray-900 border border-gray-600 rounded px-3 py-2 text-sm font-mono mb-3 focus:outline-none focus:border-indigo-500"
          value={val} onChange={e => setVal(e.target.value)}
          placeholder="ADMIN_API_KEY 값 입력..."
          type="password"
        />
        <div className="flex gap-2 justify-end">
          <button onClick={onClose} className="text-sm px-3 py-1.5 rounded bg-gray-700 hover:bg-gray-600 text-gray-300">취소</button>
          <button onClick={save}   className="text-sm px-3 py-1.5 rounded bg-indigo-700 hover:bg-indigo-600 text-white">저장</button>
        </div>
      </div>
    </div>
  )
}

export default function App() {
  const [tab, setTab]       = useState('dashboard')
  const [mode, setMode]     = useState(null)
  const [showKey, setShowKey] = useState(false)
  const sse = useSSE()

  useEffect(() => {
    api.get('/health')
      .then((d) => setMode(d.mode))
      .catch(() => setMode('UNKNOWN'))
  }, [])

  return (
    <div className="min-h-screen bg-gray-900 text-gray-100">
      {showKey && <AdminKeyModal onClose={() => setShowKey(false)} />}
      {/* 헤더 */}
      <header className="bg-gray-800 border-b border-gray-700 sticky top-0 z-10">
        <div className="max-w-screen-2xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-xl font-bold">⚡ AutoTrade</span>
            {mode && (
              <span className={`text-xs font-semibold px-2 py-0.5 rounded-full border
                ${mode === 'PAPER'
                  ? 'border-yellow-500 text-yellow-400 bg-yellow-900/30'
                  : 'border-green-500 text-green-400 bg-green-900/30'}`}>
                {mode}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <nav className="flex gap-1">
              {TABS.map((t) => (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={`px-4 py-1.5 rounded-lg text-sm font-medium transition-colors
                    ${tab === t.id
                      ? 'bg-gray-700 text-white'
                      : 'text-gray-400 hover:text-white hover:bg-gray-700/50'}`}
                >
                  {t.label}
                </button>
              ))}
            </nav>
            <button
              onClick={() => setShowKey(true)}
              title="관리자 API 키 설정"
              className="ml-2 text-gray-500 hover:text-gray-300 text-xs px-2 py-1.5 rounded hover:bg-gray-700"
            >
              🔑
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-6">
        {tab === 'dashboard' && <Dashboard sse={sse} />}
        {tab === 'chart'     && <ChartView sse={sse} />}
        {tab === 'strategy'  && <StrategyControl />}
        {tab === 'backtest'  && <TradeHistory />}
      </main>
    </div>
  )
}
