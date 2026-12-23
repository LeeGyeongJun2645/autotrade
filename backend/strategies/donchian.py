"""Donchian 채널 앙상블 추세추종 전략.

논문: Zarattini·Pagani·Barbon "Catching Crypto Trends" (SSRN 5209907)
업비트 환경 맞춤 구현 — 자세한 수정 근거는 docs/DECISIONS.md 참고.

신호 로직 (종목별, 일봉 종가 기준):
  진입: 종가 ≥ 직전 L일 최고 종가  → BUY
  청산 근사: 종가 < 현재 L일 중간선 → SELL
  앙상블: 9개 기간 중 과반수 BUY → 최종 BUY

주의: 논문의 중간선 트레일링 스탑(매일 올리기)은 상태(state) 추적이
필요하므로 백테스트 엔진(_DonchianStrategy)과 실거래 포지션 갱신에서
별도 구현한다. 이 함수는 상태 없는 근사치를 반환한다.
"""

from __future__ import annotations

from backend.strategies import OHLCVList, StrategyResult

# 논문 Table 1 기반 9개 기간 (코인/주식 공통)
# 우리 수정: 논문은 BTC/ETH/BNB 대상이었으나 업비트 KRW 유니버스에 그대로 적용
PERIODS = [5, 10, 20, 30, 60, 90, 150, 250, 360]


def _donchian_signal(ohlcv: OHLCVList, period: int) -> tuple[str, float]:
    """단일 Donchian 채널 신호 + 현재 중간선 반환.

    Returns:
        (signal, mid) — signal: 'BUY'|'SELL'|'HOLD', mid: 현재 중간선 가격
    """
    if len(ohlcv) < period + 1:
        return "HOLD", 0.0

    highs = [float(d["high"]) for d in ohlcv]
    lows  = [float(d["low"])  for d in ohlcv]
    close = float(ohlcv[-1]["close"])

    # 현재 봉 직전 L봉 기준 (오늘 봉은 미완성 가능성 → 제외)
    upper = max(highs[-(period + 1):-1])
    lower = min(lows[-(period + 1):-1])
    mid   = (upper + lower) / 2  # Donchian 중간선

    if close > upper:
        return "BUY", mid
    if close < mid:
        # 상태 없는 근사: 종가 < 현재 중간선 → SELL
        # 엄밀한 트레일링 스탑(max(전일 스탑, 당일 중간선))은 엔진/포지션에서 관리
        return "SELL", mid
    return "HOLD", mid


def analyze(
    ohlcv: OHLCVList,
    periods: list[int] | None = None,
    is_crypto: bool = False,
) -> StrategyResult:
    """Donchian 채널 앙상블 분석.

    Args:
        ohlcv:     OHLCV 데이터 (오래된 순, 최소 361봉 권장)
        periods:   채널 너비 목록. None이면 PERIODS(9개) 사용
        is_crypto: 현재 미사용 — 논문과 동일하게 코인/주식 구분 없음
    """
    if periods is None:
        periods = PERIODS

    buy_votes  = 0
    sell_votes = 0
    vote_detail: list[str] = []
    mid_prices: dict[int, float] = {}

    for p in periods:
        sig, mid = _donchian_signal(ohlcv, p)
        mid_prices[p] = mid
        if sig == "BUY":
            buy_votes += 1
            vote_detail.append(f"D{p}↑")
        elif sig == "SELL":
            sell_votes += 1
            vote_detail.append(f"D{p}↓")
        else:
            vote_detail.append(f"D{p}-")

    n = len(periods)
    threshold = n / 2  # 과반수 초과

    detail = " | ".join(vote_detail)
    metadata = {
        "buy_votes":  buy_votes,
        "sell_votes": sell_votes,
        "periods":    periods,
        "mid_prices": mid_prices,  # 트레일링 스탑 초기값으로 활용
    }

    if buy_votes > threshold:
        return StrategyResult(
            signal="BUY",
            reason=f"Donchian 앙상블 BUY {buy_votes}/{n} [{detail}]",
            metadata=metadata,
        )
    if sell_votes > threshold:
        return StrategyResult(
            signal="SELL",
            reason=f"Donchian 앙상블 SELL {sell_votes}/{n} [{detail}]",
            metadata=metadata,
        )
    return StrategyResult(
        signal="HOLD",
        reason=f"Donchian 앙상블 HOLD (BUY:{buy_votes} SELL:{sell_votes}) [{detail}]",
        metadata=metadata,
    )
