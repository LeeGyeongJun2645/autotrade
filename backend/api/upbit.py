"""업비트(Upbit) REST API 클라이언트.

공개 엔드포인트(시세): 인증 없이 호출.
비공개 엔드포인트(잔고·주문): JWT(HS256) 서명 헤더 필요.
업비트 공식 문서: https://docs.upbit.com/reference
"""

import asyncio
import hashlib
import logging
import uuid
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt

from backend.config import settings
from backend.core.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

_BASE = "https://api.upbit.com/v1"
_TIMEOUT = 10
_MIN_ORDER_KRW = 5_000  # 업비트 최소 주문 금액 (원)

# 업비트 주문 API: 초당 8회 제한 (공식 10회보다 여유 있게)
_order_limiter = RateLimiter(max_calls=8, period=1.0)


def _require_upbit_keys() -> tuple[str, str]:
    """업비트 API 키 존재 여부 확인. 미설정 시 명확한 에러 발생."""
    if not settings.upbit_access_key or not settings.upbit_secret_key:
        raise RuntimeError(
            "업비트 API 키가 설정되지 않았습니다. "
            ".env 파일에 UPBIT_ACCESS_KEY, UPBIT_SECRET_KEY 를 입력하세요."
        )
    return settings.upbit_access_key, settings.upbit_secret_key


def _auth_header(query: dict | None = None) -> dict[str, str]:
    """업비트 JWT 인증 헤더 생성.

    query 파라미터가 있는 요청(주문·잔고)은 query_hash 포함.
    업비트 보안 정책: 요청 파라미터를 urlencode → SHA-512 해시 → JWT payload 삽입.
    """
    access_key, secret_key = _require_upbit_keys()

    payload: dict[str, Any] = {
        "access_key": access_key,
        "nonce": str(uuid.uuid4()),
    }
    if query:
        encoded = urlencode(query, doseq=True).encode()
        query_hash = hashlib.sha512(encoded).hexdigest()
        payload["query_hash"] = query_hash
        payload["query_hash_alg"] = "SHA512"

    token = jwt.encode(payload, secret_key, algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


def _raise_for_upbit_error(data: Any) -> None:
    """업비트 API 오류 응답 감지 및 예외 발생."""
    if isinstance(data, dict) and "error" in data:
        err = data["error"]
        raise RuntimeError(f"업비트 API 오류: {err.get('message')} (name={err.get('name')})")


# ── ticker extra 데이터 (acc_ask/bid ratio, 52주 고저가) ─────────────

_TICKER_EXTRA_CACHE: dict[str, tuple[dict, float]] = {}
_TICKER_EXTRA_TTL = 600.0  # 10분 캐시


async def get_ticker_extra(symbol: str) -> dict:
    """업비트 ticker에서 acc_ask/bid 비율, 52주 고저가 조회.

    Returns:
        {
            "ask_bid_ratio":     float,  # acc_bid/(acc_ask+acc_bid) — >0.5=매수우세
            "week52_high_ratio": float,  # current/highest_52w - 1 (음수=고점 아래)
            "week52_low_ratio":  float,  # current/lowest_52w  - 1 (양수=저점 위)
        }
    """
    import time as _t
    now = _t.time()
    if symbol in _TICKER_EXTRA_CACHE:
        cached, ts = _TICKER_EXTRA_CACHE[symbol]
        if now - ts < _TICKER_EXTRA_TTL:
            return cached
    _DEFAULT = {"ask_bid_ratio": 0.5, "week52_high_ratio": -0.05, "week52_low_ratio": 0.5}
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as c:
            r = await c.get(f"{_BASE}/ticker", params={"markets": symbol})
            r.raise_for_status()
            d = r.json()
        if not d:
            return _DEFAULT
        t = d[0]
        ask = float(t.get("acc_ask_volume") or 0)
        bid = float(t.get("acc_bid_volume") or 0)
        ratio = bid / (ask + bid) if (ask + bid) > 0 else 0.5
        price = float(t.get("trade_price") or 0)
        h52 = float(t.get("highest_52_week_price") or 0)
        l52 = float(t.get("lowest_52_week_price") or 0)
        result = {
            "ask_bid_ratio":     ratio,
            "week52_high_ratio": (price / h52 - 1) if h52 > 0 else -0.05,
            "week52_low_ratio":  (price / l52 - 1) if l52 > 0 else 0.5,
        }
        _TICKER_EXTRA_CACHE[symbol] = (result, now)
        return result
    except Exception as e:
        logger.debug("[Upbit] %s ticker_extra 실패: %s", symbol, e)
        return _DEFAULT


# ── 거래대금 상위 티커 조회 (공개) ──────────────────────────────────

_TOP_TICKERS_CACHE: tuple[list[str], float] | None = None
_TOP_TICKERS_TTL = 300.0  # 5분 캐시


async def get_top_tickers(n: int = 50) -> list[str]:
    """KRW 마켓 중 24시간 거래대금 상위 N개 티커 반환.

    업비트 전체 266개 KRW 마켓을 조회해 거래대금 순으로 정렬.
    5분 캐시로 API 호출 최소화.
    """
    global _TOP_TICKERS_CACHE
    import time
    now = time.time()
    if _TOP_TICKERS_CACHE and now - _TOP_TICKERS_CACHE[1] < _TOP_TICKERS_TTL:
        return _TOP_TICKERS_CACHE[0][:n]

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        # 1) 전체 마켓 목록
        resp = await client.get(f"{_BASE}/market/all", params={"isDetails": "false"})
        resp.raise_for_status()
        krw_markets = [m["market"] for m in resp.json() if m["market"].startswith("KRW-")]

        # 2) 100개씩 나눠서 현재가(거래대금 포함) 조회
        all_tickers: list[dict] = []
        for i in range(0, len(krw_markets), 100):
            batch = krw_markets[i:i + 100]
            r = await client.get(f"{_BASE}/ticker", params={"markets": ",".join(batch)})
            r.raise_for_status()
            all_tickers.extend(r.json())

    sorted_markets = sorted(all_tickers, key=lambda x: float(x.get("acc_trade_price_24h") or 0), reverse=True)
    # 필터: 현재가 500원 미만 또는 일 거래대금 50억 미만 코인 제외
    # 6원짜리 잡코인은 한 틱=1원=16%로 수수료 왕복 0.2%를 상회할 수 없음
    _MIN_PRICE = 500
    _MIN_DAILY_VOLUME = 5_000_000_000  # 50억
    filtered = [
        d for d in sorted_markets
        if float(d.get("trade_price") or 0) >= _MIN_PRICE
        and float(d.get("acc_trade_price_24h") or 0) >= _MIN_DAILY_VOLUME
    ]
    top = [d["market"] for d in filtered]
    _TOP_TICKERS_CACHE = (top, now)
    logger.info("[Upbit] 필터 후 유효 코인: %d개 (500원↑, 거래대금50억↑) 상위%d: %s",
                len(top), min(n, len(top)), top[:n])
    return top[:n]


_STABLECOINS = {
    "KRW-USDT", "KRW-USDC", "KRW-DAI", "KRW-TUSD", "KRW-BUSD",
    "KRW-USDD", "KRW-FRAX", "KRW-GUSD",
}

_UNIVERSE_CACHE: tuple[list[str], float] | None = None
_UNIVERSE_TTL = 86_400.0  # 하루 (월간 갱신은 scheduler에서 강제 갱신)


async def get_universe(n: int = 20) -> list[str]:
    """v3 유니버스 자동 선정.

    조건:
    - KRW 마켓
    - 24h 거래대금 ≥ 30억 원 (30B KRW)
    - 가격 ≥ 500원 (최소 틱 사이즈 필터)
    - 스테이블코인 제외
    - 거래대금 기준 상위 N개 (기본 20)

    참고: 논문의 "365일 상장" 조건은 업비트 API에서 직접 조회 불가이므로
    거래대금 하한(30억) 필터로 근사 대체. 신규 상장 단기 급등 코인은
    대부분 30일 평균 거래대금이 낮아 자연 제외됨. docs/DECISIONS.md 참고.
    """
    global _UNIVERSE_CACHE
    import time
    now = time.time()
    if _UNIVERSE_CACHE and now - _UNIVERSE_CACHE[1] < _UNIVERSE_TTL:
        return _UNIVERSE_CACHE[0][:n]

    _MIN_VOLUME = 30_000_000_000  # 30B KRW (v3 규정)
    _MIN_PRICE = 500

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(f"{_BASE}/market/all", params={"isDetails": "false"})
        resp.raise_for_status()
        krw_markets = [
            m["market"] for m in resp.json()
            if m["market"].startswith("KRW-") and m["market"] not in _STABLECOINS
        ]

        all_tickers: list[dict] = []
        for i in range(0, len(krw_markets), 100):
            batch = krw_markets[i:i + 100]
            r = await client.get(f"{_BASE}/ticker", params={"markets": ",".join(batch)})
            r.raise_for_status()
            all_tickers.extend(r.json())

    filtered = [
        d for d in all_tickers
        if float(d.get("acc_trade_price_24h") or 0) >= _MIN_VOLUME
        and float(d.get("trade_price") or 0) >= _MIN_PRICE
        and d["market"] not in _STABLECOINS
    ]
    filtered.sort(key=lambda d: float(d.get("acc_trade_price_24h") or 0), reverse=True)
    universe = [d["market"] for d in filtered[:n]]

    _UNIVERSE_CACHE = (universe, now)
    logger.info("[Universe] 선정 완료: %d개 / 후보 %d개 → %s", len(universe), len(filtered), universe)
    return universe


async def invalidate_universe_cache() -> None:
    """유니버스 캐시 강제 만료 (월간 갱신 cron에서 호출)."""
    global _UNIVERSE_CACHE
    _UNIVERSE_CACHE = None
    logger.info("[Universe] 캐시 초기화 — 다음 호출 시 재선정")


async def get_momentum_tickers(n: int = 7, max_change: float = 0.15) -> list[str]:
    """24h 상승률 + 거래대금 기반 모멘텀 상위 N개 티커.

    - 거래대금 50억↑, 가격 500원↑ 필터
    - 24h 상승률 0~15% 구간만 (하락 및 과열 제외)
    - 스테이블코인(USDT/USDC/DAI) 제외
    - 스코어 = 상승률 60% + 거래대금 40% (정규화)
    - KRW-BTC 항상 포함 (기준 종목)
    """
    import time
    _EXCLUDE = {"KRW-USDT", "KRW-USDC", "KRW-DAI"}
    _MIN_PRICE = 500
    _MIN_DAILY_VOLUME = 5_000_000_000  # 50억

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(f"{_BASE}/market/all", params={"isDetails": "false"})
        resp.raise_for_status()
        krw_markets = [m["market"] for m in resp.json() if m["market"].startswith("KRW-")]

        all_tickers: list[dict] = []
        for i in range(0, len(krw_markets), 100):
            batch = krw_markets[i:i + 100]
            r = await client.get(f"{_BASE}/ticker", params={"markets": ",".join(batch)})
            r.raise_for_status()
            all_tickers.extend(r.json())

    candidates = [
        d for d in all_tickers
        if d["market"] not in _EXCLUDE
        and float(d.get("trade_price") or 0) >= _MIN_PRICE
        and float(d.get("acc_trade_price_24h") or 0) >= _MIN_DAILY_VOLUME
        and 0 < float(d.get("signed_change_rate") or 0) < max_change
    ]

    if not candidates:
        logger.warning("[모멘텀] 상승 종목 없음 → BTC 단독 반환")
        return ["KRW-BTC"]

    max_vol = max(float(d.get("acc_trade_price_24h") or 1) for d in candidates)
    for d in candidates:
        norm_chg = float(d.get("signed_change_rate") or 0) / max_change
        norm_vol = float(d.get("acc_trade_price_24h") or 0) / max_vol
        d["_score"] = 0.6 * norm_chg + 0.4 * norm_vol

    candidates.sort(key=lambda d: d["_score"], reverse=True)
    selected = [d["market"] for d in candidates[:n]]

    # 상승 종목이 n개 미만이면 거래대금 상위로 나머지 채움 (하락장 안전장치)
    if len(selected) < n:
        vol_pool = sorted(
            [d for d in all_tickers
             if d["market"] not in _EXCLUDE
             and float(d.get("trade_price") or 0) >= _MIN_PRICE
             and float(d.get("acc_trade_price_24h") or 0) >= _MIN_DAILY_VOLUME
             and d["market"] not in set(selected)],
            key=lambda d: float(d.get("acc_trade_price_24h") or 0),
            reverse=True,
        )
        selected.extend(d["market"] for d in vol_pool[:n - len(selected)])
        logger.info("[모멘텀] 상승 종목 부족 → 거래대금 상위로 보완: %s", selected)

    if "KRW-BTC" not in selected:
        selected[-1] = "KRW-BTC"

    logger.info("[모멘텀] 상위%d 선택: %s", len(selected),
                [(d["market"], f"{float(d.get('signed_change_rate',0))*100:.1f}%") for d in candidates[:n]])
    return selected


# ── 현재가 조회 (공개) ───────────────────────────────────────────

async def get_price(ticker: str) -> dict[str, Any]:
    """업비트 현재가(ticker) 조회.

    Args:
        ticker: 마켓 코드 (예: 'KRW-BTC', 'KRW-ETH')

    Returns:
        {
            "ticker": str,
            "current_price": float,
            "open_price": float,
            "high_price": float,
            "low_price": float,
            "prev_close": float,
            "volume": float,       # 24시간 거래량(코인 수)
            "trade_value": float,  # 24시간 거래대금(원)
            "change_rate": float,  # 전일 대비 등락률 (소수, 예: 0.03 = +3%)
        }
    """
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(f"{_BASE}/ticker", params={"markets": ticker})
        resp.raise_for_status()
        data = resp.json()

    _raise_for_upbit_error(data)

    if not data:
        raise ValueError(f"업비트에서 해당 마켓을 찾을 수 없습니다: {ticker}")

    t = data[0]
    return {
        "ticker": ticker,
        "current_price": float(t["trade_price"]),
        "open_price": float(t["opening_price"]),
        "high_price": float(t["high_price"]),
        "low_price": float(t["low_price"]),
        "prev_close": float(t["prev_closing_price"]),
        "volume": float(t["acc_trade_volume_24h"]),
        "trade_value": float(t["acc_trade_price_24h"]),
        "change_rate": float(t["signed_change_rate"]),
    }


# ── 배치 현재가 조회 (공개) ─────────────────────────────────────

async def get_prices_batch(tickers: list[str]) -> dict[str, float]:
    """여러 티커 현재가 한 번에 조회 (429 방지 — 단일 요청).

    Args:
        tickers: 마켓 코드 리스트 (예: ['KRW-BTC', 'KRW-ETH'])

    Returns:
        {ticker: current_price, ...}
    """
    if not tickers:
        return {}
    markets = ",".join(tickers)
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(f"{_BASE}/ticker", params={"markets": markets})
            resp.raise_for_status()
            return {item["market"]: float(item["trade_price"]) for item in resp.json()}
    except Exception as e:
        logger.warning("[Upbit] 배치 현재가 조회 실패: %s", e)
        return {}


# ── 배치 티커 정보 조회 (유니버스 거래대금 근거용) ─────────────────

async def get_ticker_info(tickers: list[str]) -> dict[str, dict]:
    """여러 티커의 현재가·거래대금 정보 한번에 조회.

    Returns:
        {ticker: {"market": str, "acc_trade_price_24h": float, "trade_price": float}}
    """
    if not tickers:
        return {}
    markets = ",".join(tickers)
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(f"{_BASE}/ticker", params={"markets": markets})
            resp.raise_for_status()
            return {
                item["market"]: {
                    "market":               item["market"],
                    "acc_trade_price_24h":  float(item.get("acc_trade_price_24h") or 0),
                    "trade_price":          float(item.get("trade_price") or 0),
                }
                for item in resp.json()
            }
    except Exception as e:
        logger.warning("[Upbit] 배치 티커정보 조회 실패: %s", e)
        return {}


# ── 호가창 조회 (공개) ───────────────────────────────────────────

async def get_orderbook(ticker: str) -> dict[str, Any]:
    """업비트 호가창(매수벽/매도벽) 분석.

    Returns:
        {
            "bid_ask_spread": float,   # (최저매도 - 최고매수) / 최고매수
            "buy_pressure":  float,    # 매수호가 총량 / (매수+매도 총량)  0~1
            "bid_wall":      float,    # 매수 최대 단일 잔량 / 총 매수 잔량
            "ask_wall":      float,    # 매도 최대 단일 잔량 / 총 매도 잔량
            "total_bid_qty": float,
            "total_ask_qty": float,
        }
    """
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(f"{_BASE}/orderbook", params={"markets": ticker})
        resp.raise_for_status()
        data = resp.json()

    if not data:
        return {}

    ob = data[0]
    units = ob.get("orderbook_units", [])
    if not units:
        return {}

    bid_prices = [u["bid_price"] for u in units]
    ask_prices = [u["ask_price"] for u in units]
    bid_sizes  = [u["bid_size"]  for u in units]
    ask_sizes  = [u["ask_size"]  for u in units]

    best_bid   = max(bid_prices) if bid_prices else 0
    best_ask   = min(ask_prices) if ask_prices else 0
    spread     = (best_ask - best_bid) / best_bid if best_bid > 0 else 0

    total_bid  = sum(bid_sizes)
    total_ask  = sum(ask_sizes)
    total_all  = total_bid + total_ask

    return {
        "bid_ask_spread": round(spread, 6),
        "buy_pressure":   round(total_bid / total_all, 4) if total_all > 0 else 0.5,
        "bid_wall":       round(max(bid_sizes) / total_bid, 4) if total_bid > 0 else 0,
        "ask_wall":       round(max(ask_sizes) / total_ask, 4) if total_ask > 0 else 0,
        "total_bid_qty":  round(total_bid, 4),
        "total_ask_qty":  round(total_ask, 4),
    }


# ── 캔들(OHLCV) 조회 (공개) ─────────────────────────────────────

def _parse_candle(c: dict) -> dict[str, Any]:
    return {
        "date":        c["candle_date_time_kst"],
        "open":        float(c["opening_price"]),
        "high":        float(c["high_price"]),
        "low":         float(c["low_price"]),
        "close":       float(c["trade_price"]),
        "volume":      float(c["candle_acc_trade_volume"]),
        "trade_value": float(c["candle_acc_trade_price"]),
    }


async def get_ohlcv(
    ticker: str,
    interval: str = "days",
    count: int = 200,
) -> list[dict[str, Any]]:
    """업비트 캔들 데이터 조회. 최신 캔들이 리스트 앞에 옴(내림차순).

    count > 200 이면 자동 페이징하여 최대 count개 수집.
    429 Too Many Requests 시 최대 3회 재시도 (1s / 3s / 6s backoff).
    """
    import logging as _logging
    _log = _logging.getLogger(__name__)

    url = f"{_BASE}/candles/{interval}"
    result: list[dict] = []
    to_param: str | None = None
    max_pages = max(1, (count + 199) // 200) + 1  # 필요 페이지 수 + 여유 1

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        for _ in range(max_pages):
            if len(result) >= count:
                break
            fetch = min(200, count - len(result))
            params: dict = {"market": ticker, "count": fetch}
            if to_param:
                params["to"] = to_param

            # 429 재시도 (backoff: 1s → 3s → 6s)
            for _attempt, _wait in enumerate([0, 1, 3, 6]):
                if _wait:
                    await asyncio.sleep(_wait)
                resp = await client.get(url, params=params)
                if resp.status_code != 429:
                    break
                _log.warning("[Upbit] 429 Too Many Requests (%s), %d초 후 재시도", ticker, [1, 3, 6][min(_attempt, 2)])
            resp.raise_for_status()
            data = resp.json()
            _raise_for_upbit_error(data)

            if not data:
                break

            result.extend([_parse_candle(c) for c in data])

            if len(data) < fetch:
                break  # 더 이상 데이터 없음

            # 다음 페이지: 마지막 캔들의 시간 기준
            oldest = data[-1]["candle_date_time_utc"]
            if to_param and oldest[:19] == to_param[:19]:  # 진전 없음 → 무한루프 방지
                break
            # Upbit API는 timezone suffix 필요 (없으면 KST로 해석될 수 있음)
            to_param = oldest if oldest.endswith(("Z", "+00:00")) else oldest + "+00:00"

    if not result:
        raise ValueError(f"캔들 데이터 없음: {ticker} / {interval}")
    return result


# ── 잔고 조회 (비공개) ───────────────────────────────────────────

async def get_balance() -> dict[str, Any]:
    """업비트 전체 잔고 조회.

    보유 코인 현재가는 asyncio.gather 로 병렬 조회.

    Returns:
        {
            "krw": float,
            "holdings": [
                {
                    "ticker": str,           # 예: 'BTC'
                    "balance": float,        # 보유 수량
                    "avg_buy_price": float,
                    "current_value": float,  # 현재가 기준 평가액 (원)
                }
            ]
        }
    """
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(f"{_BASE}/accounts", headers=_auth_header())
        resp.raise_for_status()
        data = resp.json()

    _raise_for_upbit_error(data)

    krw = 0.0
    raw_holdings = []
    for item in data:
        currency = item.get("currency", "")
        # locked가 문자열 "None" 또는 None인 경우 0으로 처리
        _locked_raw = item.get("locked")
        _locked = 0.0
        if _locked_raw not in (None, "", "None", "null"):
            try:
                _locked = float(_locked_raw)
            except (ValueError, TypeError):
                _locked = 0.0
        balance = float(item.get("balance") or 0) + _locked
        if currency == "KRW":
            # KRW: locked는 미체결 매수 주문 잠금분 → 실제 가용 잔액에서 제외
            krw = float(item.get("balance") or 0)
            continue
        if balance <= 0:
            continue
        raw_holdings.append({
            "ticker": currency,
            "balance": balance,
            "avg_buy_price": float(item["avg_buy_price"]),
        })

    # 보유 코인 현재가 병렬 조회
    async def _fetch_value(h: dict) -> dict:
        try:
            price_data = await get_price(f"KRW-{h['ticker']}")
            current_price = price_data["current_price"]
        except Exception:
            current_price = h["avg_buy_price"]
        return {**h, "current_value": h["balance"] * current_price}

    holdings = await asyncio.gather(*[_fetch_value(h) for h in raw_holdings])

    return {"krw": krw, "holdings": list(holdings)}


# ── 시장가 매수 (비공개) ─────────────────────────────────────────

async def place_buy_order(ticker: str, amount_krw: float) -> dict[str, Any]:
    """업비트 시장가 매수 주문.

    Args:
        ticker:     마켓 코드 (예: 'KRW-BTC')
        amount_krw: 매수에 사용할 원화 금액 (최소 5,000원)

    Returns:
        {"uuid": str, "side": "bid", "ord_type": "price", "price": float, "state": str}
    """
    if amount_krw < _MIN_ORDER_KRW:
        raise ValueError(f"업비트 최소 주문 금액은 {_MIN_ORDER_KRW:,}원입니다. 요청: {amount_krw:.0f}원")

    await _order_limiter.acquire()
    body = {
        "market": ticker,
        "side": "bid",
        "price": str(int(amount_krw)),  # 업비트는 원화 정수 권장
        "ord_type": "price",
    }
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            f"{_BASE}/orders",
            json=body,
            headers=_auth_header(body),
        )
        resp.raise_for_status()
        data = resp.json()

    _raise_for_upbit_error(data)
    logger.info("[업비트 매수] %s %.0f원 | uuid: %s", ticker, amount_krw, data.get("uuid"))
    return {
        "uuid": data.get("uuid", ""),
        "side": data.get("side", ""),
        "ord_type": data.get("ord_type", ""),
        "price": float(data.get("price") or 0),
        "state": data.get("state", ""),
    }


# ── 시장가 매도 (비공개) ─────────────────────────────────────────

async def place_sell_order(ticker: str, volume: float) -> dict[str, Any]:
    """업비트 시장가 매도 주문.

    Args:
        ticker: 마켓 코드 (예: 'KRW-BTC')
        volume: 매도 수량 (코인 개수, 소수점 8자리까지)

    Returns:
        {"uuid": str, "side": "ask", "ord_type": "market", "volume": float, "state": str}
    """
    if volume <= 0:
        raise ValueError(f"매도 수량은 0보다 커야 합니다. 요청: {volume}")

    await _order_limiter.acquire()
    body = {
        "market": ticker,
        "side": "ask",
        "volume": f"{volume:.8f}",
        "ord_type": "market",
    }
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            f"{_BASE}/orders",
            json=body,
            headers=_auth_header(body),
        )
        resp.raise_for_status()
        data = resp.json()

    _raise_for_upbit_error(data)
    logger.info("[업비트 매도] %s %.8f | uuid: %s", ticker, volume, data.get("uuid"))
    return {
        "uuid": data.get("uuid", ""),
        "side": data.get("side", ""),
        "ord_type": data.get("ord_type", ""),
        "volume": float(data.get("volume") or 0),
        "state": data.get("state", ""),
    }


# ── 주문 상태 조회 (비공개) ──────────────────────────────────────

async def get_order(order_uuid: str) -> dict[str, Any]:
    """업비트 주문 상태 조회.

    Args:
        order_uuid: place_buy_order / place_sell_order 반환 uuid

    Returns:
        {"uuid": str, "state": str, "executed_volume": float, "paid_fee": float}
        state: 'wait' | 'watch' | 'done' | 'cancel'
    """
    query = {"uuid": order_uuid}
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(
            f"{_BASE}/order",
            params=query,
            headers=_auth_header(query),
        )
        resp.raise_for_status()
        data = resp.json()

    _raise_for_upbit_error(data)
    return {
        "uuid": data.get("uuid", ""),
        "state": data.get("state", ""),
        "executed_volume": float(data.get("executed_volume") or 0),
        "paid_fee": float(data.get("paid_fee") or 0),
    }
