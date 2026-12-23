import { useState, useEffect, useCallback } from 'react'
import { api } from '../api.js'

const fmt = (n) => Number(Math.round(n)).toLocaleString('ko-KR')
const sign = (n) => n >= 0 ? '+' : ''
const fmtB = (n) => {
  if (n == null) return '—'
  if (n >= 1e12) return `${(n / 1e12).toFixed(1)}조`
  if (n >= 1e8)  return `${(n / 1e8).toFixed(0)}억`
  return `${fmt(n)}원`
}

function BalanceCard({ title, children }) {
  return (
    <div className="bg-gray-800 rounded-xl p-4 border border-gray-700">
      <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-3">{title}</h3>
      {children}
    </div>
  )
}

function Stat({ label, value, color = 'text-white' }) {
  return (
    <div className="flex justify-between items-center py-1">
      <span className="text-gray-400 text-sm">{label}</span>
      <span className={`font-mono text-sm font-medium ${color}`}>{value}</span>
    </div>
  )
}

// ── 페이퍼 원장 카드 ─────────────────────────────────────────────
function PaperLedgerCard() {
  const [data, setData] = useState(null)

  useEffect(() => {
    const load = async () => {
      try { setData(await api.get('/paper/balance')) } catch { /* ignore */ }
    }
    load()
    const id = setInterval(load, 30_000)
    return () => clearInterval(id)
  }, [])

  if (!data) return null
  const pnlColor = data.pnl >= 0 ? 'text-green-400' : 'text-red-400'

  return (
    <BalanceCard title="PAPER 원장 (초기자본 1,000,000원)">
      <Stat label="초기자본"   value={`${fmt(data.initial)}원`} />
      <Stat label="현재잔액"   value={`${fmt(data.balance)}원`} color="text-blue-300" />
      <Stat label="손익"       value={`${sign(data.pnl)}${fmt(Math.abs(data.pnl))}원`} color={pnlColor} />
      <Stat label="손익률"     value={`${sign(data.pnl_pct)}${data.pnl_pct?.toFixed(4)}%`} color={pnlColor} />
      <Stat label="거래건수"   value={`${data.records}건`} />
    </BalanceCard>
  )
}

// ── Donchian 신호 패널 ───────────────────────────────────────────
function DonchianSignals() {
  const [data, setData] = useState(null)

  useEffect(() => {
    const load = async () => {
      try { setData(await api.get('/strategy/signals')) } catch { /* ignore */ }
    }
    load()
    const id = setInterval(load, 10_000)
    return () => clearInterval(id)
  }, [])

  if (!data) return (
    <div className="bg-gray-800 rounded-xl border border-gray-700 p-5">
      <p className="text-gray-500 text-sm">신호 로딩 중...</p>
    </div>
  )

  const signals = Object.entries(data.signals || {})

  return (
    <div className="bg-gray-800 rounded-xl border border-gray-700 overflow-hidden">
      <div className="px-5 py-4 border-b border-gray-700 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="font-semibold">Donchian 앙상블 신호</span>
          <span className="text-xs text-gray-500">유니버스 {data.universe_count}개 · 10초 갱신</span>
        </div>
      </div>

      {signals.length === 0 ? (
        <p className="text-gray-500 text-sm text-center py-8">신호 없음 — 스케줄러 실행 대기 중</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-gray-400 text-xs border-b border-gray-700">
                {['티커', '요약', '매수/전체', '트레일링 스탑', '스탑과의 거리', '목표 비중', '신호'].map(h => (
                  <th key={h} className="text-left px-4 py-2 font-medium whitespace-nowrap">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {signals.map(([ticker, s]) => {
                const isBuy  = s.signal === 'BUY'
                const isSell = s.signal === 'SELL'
                return (
                  <tr key={ticker} className="border-b border-gray-700/40 hover:bg-gray-700/20">
                    <td className="px-4 py-2 font-mono font-semibold text-white">{ticker.replace('KRW-', '')}</td>
                    <td className="px-4 py-2 text-xs text-gray-300">{s.summary}</td>
                    <td className="px-4 py-2">
                      <div className="flex items-center gap-1">
                        <div className="w-16 h-1.5 bg-gray-700 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-green-500 rounded-full"
                            style={{ width: `${(s.buy_votes / s.total_periods) * 100}%` }}
                          />
                        </div>
                        <span className="font-mono text-xs text-gray-300">{s.buy_votes}/{s.total_periods}</span>
                      </div>
                    </td>
                    <td className="px-4 py-2 font-mono text-xs text-yellow-300">
                      {s.trailing_stop ? `${fmt(Math.round(s.trailing_stop))}원` : '—'}
                    </td>
                    <td className={`px-4 py-2 font-mono text-xs ${
                      s.trailing_stop_pct != null
                        ? s.trailing_stop_pct > 0 ? 'text-green-400' : 'text-red-400'
                        : 'text-gray-500'
                    }`}>
                      {s.trailing_stop_pct != null ? `${sign(s.trailing_stop_pct)}${s.trailing_stop_pct.toFixed(2)}%` : '—'}
                    </td>
                    <td className="px-4 py-2 font-mono text-xs text-indigo-300">
                      {s.target_weight_pct != null ? `${s.target_weight_pct}%` : '—'}
                    </td>
                    <td className="px-4 py-2">
                      <span className={`text-xs font-semibold px-2 py-0.5 rounded border
                        ${isBuy  ? 'bg-green-900/60 text-green-300 border-green-700'
                        : isSell ? 'bg-red-900/60 text-red-300 border-red-700'
                        :          'bg-gray-700 text-gray-400 border-gray-600'}`}>
                        {isBuy ? '매수' : isSell ? '매도' : '관망'}
                      </span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── 유니버스 패널 ────────────────────────────────────────────────
function UniversePanel() {
  const [data, setData] = useState(null)
  const [open, setOpen] = useState(false)

  useEffect(() => {
    if (!open) return
    const load = async () => {
      try { setData(await api.get('/universe')) } catch { /* ignore */ }
    }
    load()
  }, [open])

  return (
    <div className="bg-gray-800 rounded-xl border border-gray-700">
      <button
        onClick={() => setOpen(v => !v)}
        className="w-full px-5 py-4 flex items-center justify-between text-left"
      >
        <span className="font-semibold text-sm">유니버스 선정 목록 (거래대금 기준 상위 20개)</span>
        <span className="text-gray-400 text-xs">{open ? '닫기 ▲' : '펼치기 ▼'}</span>
      </button>

      {open && (
        <div className="border-t border-gray-700 overflow-x-auto">
          {!data ? (
            <p className="text-gray-500 text-sm text-center py-6">로딩 중...</p>
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="text-gray-400 text-xs border-b border-gray-700">
                  <th className="text-left px-4 py-2">#</th>
                  <th className="text-left px-4 py-2">티커</th>
                  <th className="text-right px-4 py-2">24h 거래대금</th>
                </tr>
              </thead>
              <tbody>
                {data.universe.map((item, i) => (
                  <tr key={item.ticker} className="border-b border-gray-700/30 hover:bg-gray-700/20">
                    <td className="px-4 py-1.5 text-gray-500 text-xs">{i + 1}</td>
                    <td className="px-4 py-1.5 font-mono text-white">{item.ticker.replace('KRW-', '')}</td>
                    <td className="px-4 py-1.5 font-mono text-xs text-right text-gray-300">
                      {fmtB(item.acc_trade_price_24h)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </div>
  )
}

// ── 포트폴리오 히스토리 ───────────────────────────────────────────
function PortfolioHistory() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    try {
      const res = await api.get('/portfolio/history?days=30')
      setData(res)
    } catch {
      setData(null)
    }
    setLoading(false)
  }, [])

  useEffect(() => { load() }, [load])

  const triggerSnapshot = async () => {
    try { await api.post('/portfolio/snapshot'); await load() } catch { /* ignore */ }
  }

  if (loading) return null
  if (!data || !Array.isArray(data.history) || data.history.length === 0) {
    return (
      <div className="bg-gray-800 rounded-xl border border-gray-700 p-5">
        <div className="flex items-center justify-between mb-2">
          <h3 className="font-semibold text-white">포트폴리오 손익 히스토리</h3>
          <button onClick={triggerSnapshot}
            className="text-xs bg-indigo-700 hover:bg-indigo-600 text-white px-3 py-1.5 rounded">
            지금 스냅샷 저장
          </button>
        </div>
        <p className="text-gray-500 text-sm text-center py-4">
          아직 스냅샷 없음 — 매일 16:00 KST 자동 저장 (또는 위 버튼으로 즉시 저장)
        </p>
      </div>
    )
  }

  const initial = data.initial_capital
  const latest  = data.history[data.history.length - 1]
  const pnlAmt  = Number.isFinite(latest?.pnl_amount) ? latest.pnl_amount : 0
  const pnlPct  = Number.isFinite(latest?.pnl_pct)    ? latest.pnl_pct    : 0

  return (
    <div className="bg-gray-800 rounded-xl border border-gray-700 p-5">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <h3 className="font-semibold text-white">포트폴리오 손익 히스토리</h3>
          <span className="text-xs text-gray-500">매일 16:00 자동 갱신</span>
        </div>
        <button onClick={triggerSnapshot}
          className="text-xs bg-gray-700 hover:bg-gray-600 text-gray-300 px-3 py-1.5 rounded">
          지금 저장
        </button>
      </div>

      <div className="grid grid-cols-3 gap-3 mb-4">
        <div className="bg-gray-700/50 rounded-lg p-3">
          <p className="text-xs text-gray-400 mb-1">원금</p>
          <p className="font-mono text-sm font-bold text-white">
            {initial > 0 ? `${fmt(initial)}원` : '—'}
          </p>
        </div>
        <div className="bg-gray-700/50 rounded-lg p-3">
          <p className="text-xs text-gray-400 mb-1">현재 총평가</p>
          <p className="font-mono text-sm font-bold text-white">{fmt(latest.total_value)}원</p>
        </div>
        <div className="bg-gray-700/50 rounded-lg p-3">
          <p className="text-xs text-gray-400 mb-1">원금 대비 손익</p>
          {initial > 0 ? (
            <>
              <p className={`font-mono text-sm font-bold ${pnlAmt >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                {sign(pnlAmt)}{fmt(Math.abs(pnlAmt))}원
              </p>
              <p className={`text-xs font-mono ${pnlPct >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                {sign(pnlPct)}{pnlPct.toFixed(2)}%
              </p>
            </>
          ) : (
            <p className="text-gray-500 text-xs">원금 미설정</p>
          )}
        </div>
      </div>

      <div className="overflow-x-auto max-h-60 overflow-y-auto rounded-lg border border-gray-700/50">
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-gray-800 border-b border-gray-700">
            <tr className="text-gray-400">
              {['날짜', 'KIS 현금', 'KIS 주식', '업비트 KRW', '업비트 코인', '총평가', '원금 대비'].map(h => (
                <th key={h} className="px-3 py-2 text-left font-medium whitespace-nowrap">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[...data.history].reverse().map((row, i) => {
              const pa = Number.isFinite(row.pnl_amount) ? row.pnl_amount : null
              const pp = Number.isFinite(row.pnl_pct)    ? row.pnl_pct    : null
              return (
                <tr key={i} className="border-b border-gray-700/40 hover:bg-gray-700/20">
                  <td className="px-3 py-1.5 text-gray-400 whitespace-nowrap">{row.snapshot_at?.slice(0, 16)}</td>
                  <td className="px-3 py-1.5 font-mono text-gray-300">{fmt(row.kis_cash)}</td>
                  <td className="px-3 py-1.5 font-mono text-gray-300">{fmt(row.kis_stocks)}</td>
                  <td className="px-3 py-1.5 font-mono text-gray-300">{fmt(row.upbit_krw)}</td>
                  <td className="px-3 py-1.5 font-mono text-gray-300">{fmt(row.upbit_coins)}</td>
                  <td className="px-3 py-1.5 font-mono font-semibold text-white">{fmt(row.total_value)}</td>
                  <td className={`px-3 py-1.5 font-mono font-semibold whitespace-nowrap ${
                    pa == null ? 'text-gray-600'
                    : pa >= 0 ? 'text-green-400' : 'text-red-400'
                  }`}>
                    {pa != null && pp != null
                      ? `${sign(pa)}${fmt(Math.abs(pa))}원 (${sign(pp)}${pp.toFixed(2)}%)`
                      : '원금 미설정'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ── 메인 대시보드 ────────────────────────────────────────────────
export default function Dashboard({ sse }) {
  const { positions, connected, error } = sse
  const [upbitBalance, setUpbitBalance] = useState(null)
  const [upbitError, setUpbitError]     = useState(null)
  const [loading, setLoading]           = useState(true)

  const fetchBalances = useCallback(async () => {
    try {
      const upbit = await api.get('/balance/upbit')
      setUpbitBalance(upbit)
      setUpbitError(null)
    } catch (e) {
      setUpbitError(e?.message || 'API 오류')
    }
    setLoading(false)
  }, [])

  useEffect(() => {
    fetchBalances()
    const id = setInterval(fetchBalances, 30_000)
    return () => clearInterval(id)
  }, [fetchBalances])

  const posEntries = Object.entries(positions)

  return (
    <div className="space-y-6">
      {error && (
        <div className="bg-yellow-900/50 border border-yellow-600 text-yellow-300 text-sm px-4 py-2 rounded-lg">
          ⚠ {error}
        </div>
      )}

      {/* 잔고 카드 */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* KIS: v3에서 미사용 */}
        <BalanceCard title="KIS 계좌">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-xs font-semibold px-2 py-0.5 rounded bg-gray-700 text-gray-400 border border-gray-600">
              v3 모의 실험용 (미사용)
            </span>
          </div>
          <p className="text-gray-500 text-sm">KIS 단타는 v3에서 비활성화 — Upbit Donchian 전략만 사용</p>
        </BalanceCard>

        <BalanceCard title="업비트 계좌">
          {loading ? (
            <p className="text-gray-500 text-sm">불러오는 중...</p>
          ) : upbitBalance ? (
            <>
              <Stat label="KRW 잔고" value={`${fmt(upbitBalance.krw)}원`} color="text-blue-300" />
              <Stat label="보유 코인" value={`${upbitBalance.holdings?.length ?? 0}개`} />
              {upbitBalance.holdings?.slice(0, 3).map((h) => (
                <Stat key={h.ticker} label={h.ticker} value={`${fmt(Math.round(h.current_value))}원`} />
              ))}
            </>
          ) : (
            <p className="text-gray-500 text-sm">{upbitError ?? 'Upbit API 키 미설정'}</p>
          )}
        </BalanceCard>
      </div>

      {/* PAPER 원장 */}
      <PaperLedgerCard />

      {/* Donchian 신호 */}
      <DonchianSignals />

      {/* 유니버스 목록 */}
      <UniversePanel />

      {/* 포트폴리오 히스토리 */}
      <PortfolioHistory />

      {/* 현재 포지션 */}
      <div className="bg-gray-800 rounded-xl border border-gray-700 overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-gray-700">
          <h3 className="font-semibold">현재 포지션</h3>
          <div className="flex items-center gap-2 text-xs">
            <span className={`w-2 h-2 rounded-full ${connected ? 'bg-green-400 animate-pulse' : 'bg-gray-500'}`} />
            <span className="text-gray-400">{connected ? 'SSE 실시간' : '연결 중...'}</span>
          </div>
        </div>

        {posEntries.length === 0 ? (
          <div className="text-center py-12 text-gray-500">
            <p className="text-2xl mb-2">📭</p>
            <p className="text-sm">보유 포지션 없음</p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-gray-400 text-xs border-b border-gray-700">
                  {['종목', '전략', '수량', '매수가', '트레일링 스탑', '개설일'].map(h => (
                    <th key={h} className="text-left px-4 py-3 font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {posEntries.map(([symbol, pos]) => (
                  <tr key={symbol} className="border-b border-gray-700/50 hover:bg-gray-700/30 transition-colors">
                    <td className="px-4 py-3 font-mono font-semibold text-white">{symbol}</td>
                    <td className="px-4 py-3">
                      <span className="bg-indigo-900/60 text-indigo-300 text-xs px-2 py-0.5 rounded">
                        {(pos.strategy ?? '—').replace('_', ' ')}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-mono">
                      {pos.is_crypto ? (pos.qty ?? 0).toFixed(8) : `${pos.qty ?? 0}주`}
                    </td>
                    <td className="px-4 py-3 font-mono">{fmt(Math.round(pos.entry_price))}원</td>
                    <td className="px-4 py-3 font-mono text-yellow-300">
                      {fmt(Math.round(pos.trailing_stop_price ?? pos.stop_loss_price))}원
                    </td>
                    <td className="px-4 py-3 text-gray-400 text-xs">
                      {pos.opened_at?.slice(0, 16)?.replace('T', ' ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
