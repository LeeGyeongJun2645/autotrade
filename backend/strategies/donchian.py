"""Donchian 채널 앙상블 추세추종 전략.

SSRN 5209907 기반: 다중 채널 너비 앙상블로 단일 채널 대비 강인성 향상.

매수: 현재 종가 > 최근 N봉 최고가 (채널 상단 돌파)
매도: 현재 종가 < 최근 N/2봉 최저가 (채널 하단 이탈 — 빠른 청산)
앙상블: periods 중 과반수 이상 BUY → 최종 BUY
"""

from __future__ import annotations

from backend.strategies import OHLCVList, StrategyResult

# 코인/주식별 기본 채널 너비 세트
_COIN_PERIODS  = [10, 20, 55]   # 더 빠른 시장 — 짧은 채널 포함
_STOCK_PERIODS = [20, 55, 110]  # 느린 추세 — 중기/장기 위주


def _donchian_signal(ohlcv: OHLCVList, period: int) -> str:
    """단일 Donchian 채널 신호 계산. 'BUY' | 'SELL' | 'HOLD' 반환."""
    if len(ohlcv) < period + 1:
        return "HOLD"

    highs  = [float(d["high"])  for d in ohlcv]
    lows   = [float(d["low"])   for d in ohlcv]
    close  = float(ohlcv[-1]["close"])

    # 현재 봉 직전 N봉 기준 (오늘 봉은 미완성 가능성 → 제외)
    upper = max(highs[-(period + 1):-1])
    exit_period = max(period // 2, 5)
    lower = min(lows[-(exit_period + 1):-1])

    if close > upper:
        return "BUY"
    if close < lower:
        return "SELL"
    return "HOLD"


def analyze(
    ohlcv: OHLCVList,
    periods: list[int] | None = None,
    is_crypto: bool = False,
) -> StrategyResult:
    """Donchian 채널 앙상블 분석.

    Args:
        ohlcv:     OHLCV 데이터 (오래된 순)
        periods:   채널 너비 목록. None이면 is_crypto 에 따라 기본값 사용
        is_crypto: True면 코인 기본값, False면 주식 기본값
    """
    if periods is None:
        periods = _COIN_PERIODS if is_crypto else _STOCK_PERIODS

    buy_votes  = 0
    sell_votes = 0
    vote_detail: list[str] = []

    for p in periods:
        sig = _donchian_signal(ohlcv, p)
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
    if buy_votes > threshold:
        return StrategyResult(
            signal="BUY",
            reason=f"Donchian 앙상블 BUY {buy_votes}/{n} [{detail}]",
            metadata={"buy_votes": buy_votes, "sell_votes": sell_votes, "periods": periods},
        )
    if sell_votes > threshold:
        return StrategyResult(
            signal="SELL",
            reason=f"Donchian 앙상블 SELL {sell_votes}/{n} [{detail}]",
            metadata={"buy_votes": buy_votes, "sell_votes": sell_votes, "periods": periods},
        )
    return StrategyResult(
        signal="HOLD",
        reason=f"Donchian 앙상블 HOLD (BUY:{buy_votes} SELL:{sell_votes}) [{detail}]",
        metadata={"buy_votes": buy_votes, "sell_votes": sell_votes, "periods": periods},
    )
