"""APScheduler 기반 자동매매 스케줄러.

KIS(주식): 평일 09:00~15:29 매분 실행 | 15:20 변동성 돌파 강제 매도
Upbit(코인): 24/7 5분마다 실행

포지션 상태는 인메모리(_positions)에 보관.
7단계(models/trade.py) 완성 후 DB 기록 추가 예정.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from backend.api import kis, telegram, upbit
from backend.config import settings
from backend.core.daily_report import send_daily_report

from backend.core.risk_manager import Position, RiskManager
from backend.core import sim_log
from backend.models.trade import delete_position, insert_trade, load_all_positions, upsert_position
from backend.strategies import StrategyResult
from backend.strategies import moving_average as ma_strategy
from backend.strategies import rsi as rsi_strategy
from backend.strategies import volatility_breakout as vb_strategy

logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")

# ── 주요 매크로 이벤트 (KST): 발표 ±2시간 코인 신규 매수 차단 ─────
_MACRO_EVENTS_KST = [
    # FOMC 2026 (미 동부 14:00 = KST 03:00/04:00)
    "2026-07-29 04:00", "2026-09-17 04:00", "2026-10-29 04:00", "2026-12-10 04:00",
    # US CPI 2026 (미 동부 08:30 = KST 21:30/22:30)
    "2026-07-15 22:30", "2026-08-12 22:30", "2026-09-11 22:30",
    "2026-10-14 22:30", "2026-11-12 22:30", "2026-12-10 22:30",
    # US NFP 비농업고용 2026 (보통 첫째 금요일)
    "2026-07-02 22:30", "2026-08-07 22:30", "2026-09-04 22:30",
    "2026-10-02 22:30", "2026-11-06 22:30", "2026-12-04 22:30",
]


def _is_high_risk_window() -> bool:
    """현재 KST 시각이 주요 매크로 이벤트 발표 ±2시간 이내인지 확인."""
    now = datetime.now(KST).replace(tzinfo=None)
    for es in _MACRO_EVENTS_KST:
        ev = datetime.strptime(es, "%Y-%m-%d %H:%M")
        if abs((now - ev).total_seconds()) <= 7200:
            return True
    return False


# ── 저승률 종목 정적 블랙리스트 ─────────────────────────────────────
# 거래내역 분석에서 누적 승률 < 30% + 군집손절 재발 확인된 종목
_TICKER_BLACKLIST: frozenset[str] = frozenset({
    "KRW-HP",    "KRW-SLX",
    "KRW-TAIKO", "KRW-IN",   "KRW-BREV",
    "KRW-DOGE",  "KRW-WET",  "KRW-USDT",
    "KRW-ID",    "KRW-JTO",  "KRW-DKA",
    "KRW-EDGE",  "KRW-MET2", "KRW-IOTA",
    "KRW-SONIC", "KRW-SAND",
    # 07-04 추가
    "KRW-BLAST", "KRW-ELF",  "KRW-SAHARA",
    "KRW-SOL",   "KRW-MANA",
    # 07-05 추가: EV 음수 + 저승률 확인
    "KRW-PEPE",  "KRW-BERA", "KRW-SUI",
    "KRW-BCH",   "KRW-VTHO",
    "KRW-AI",    "KRW-MIRA",
    # 07-05 2차 추가: 누적 EV < -0.1% 확인 종목
    "KRW-CHIP",  "KRW-ONDO", "KRW-NEAR",
    "KRW-MEGA",  "KRW-GAME2",
    # 07-06 추가: 거래내역 분석 WR<35% 또는 대손절 반복 종목
    "KRW-LINK",  "KRW-AWE",  "KRW-TRUMP",
    "KRW-ELSA",  "KRW-GAS",  "KRW-RED",
    "KRW-BIRB",  "KRW-ZBT",  "KRW-AQT",
})

# inquire-price 500 에러 유발 종목 (ELW, 구조화상품 등 — 거래량 상위 노출되나 API 지원 안됨)
_STOCK_PRICE_BLACKLIST: frozenset[str] = frozenset({
    "198440", "379800",
    "0167A0", "0193T0", "0193W0", "0195S0", "0195R0", "0162Z0", "0193L0", "0197X0",  # ELW/ETN 코드
})

# 가상매매 전패 종목 블랙리스트 (승률 0%, 전 에이전트 손실 기록)
_STOCK_QUALITY_BLACKLIST: frozenset[str] = frozenset({
    "008290", "066590", "034940", "012690", "413630", "252670",
    "215790",  # AI12 오늘 -23.38% 단타 손실, 전패
})

# 코인 전패·저승률 종목 블랙리스트 (실거래 데이터 기반 — 전 에이전트 공통 차단)
# KRW-O: 8trades WR=0% cum=-16.39% / KRW-MORPHO: 7trades WR=0% cum=-4.52%
# KRW-LPT: 6trades WR=0% cum=-1.75% / KRW-META2: 10trades WR=20% cum=-6.87%
_COIN_QUALITY_BLACKLIST: frozenset[str] = frozenset({
    "KRW-O", "KRW-MORPHO", "KRW-LPT", "KRW-META2",
})

# 업비트 유의종목 경보 동적 블랙리스트 (market_event.warning=true 종목)
# 1시간마다 갱신, 경보 해제 시 자동 제거
_UPBIT_WARNING_TICKERS: set[str] = set()
_UPBIT_WARNING_LAST_UPDATE: float = 0.0

# ── 글로벌 크로스-에이전트 상태 (모든 에이전트 공유) ──────────────────────
# 에이전트별 독립 cooldown의 한계: AI01 손절 → AI02~AI22는 즉시 재진입 가능
# 해결: 모듈 레벨 공유 상태로 전체 에이전트 동시 차단

_GLOBAL_COOLDOWN: dict[str, str] = {}       # ticker → 만료 ISO 시각(KST)
_GLOBAL_LOSS_COUNT: dict[str, int] = {}      # ticker → 전체 에이전트 손절 누적 횟수
_TICKER_STATS: dict[str, dict] = {}          # ticker → {"wins":0, "total":0}
_RECENT_LOSSES: list[tuple] = []             # (ticker, time.time()) — 클러스터 감지용
_PENDING_BUYS: set[str] = set()             # 현재 BUY 진행 중인 (agent_id, ticker) — 군집매수 동시진입 방지


def _set_global_cooldown(symbol: str, minutes: int = 20) -> None:
    """손절 시 전체 에이전트에 쿨다운 적용 (기본 20분 — 60분은 거래 빈도 과다 억제)."""
    until = (datetime.now(KST) + timedelta(minutes=minutes)).isoformat()
    _GLOBAL_COOLDOWN[symbol] = until
    _GLOBAL_LOSS_COUNT[symbol] = _GLOBAL_LOSS_COUNT.get(symbol, 0) + 1
    # 10회 이상 손절 → 정적 블랙리스트 추가 권고 로그
    cnt = _GLOBAL_LOSS_COUNT[symbol]
    if cnt in (5, 10, 20):
        logger.warning("[글로벌차단] %s 전체 손절 %d회 → 블랙리스트 추가 검토 권고", symbol, cnt)


def _is_global_cooldown(symbol: str) -> bool:
    """전체 에이전트 공유 쿨다운 체크."""
    until = _GLOBAL_COOLDOWN.get(symbol)
    if not until:
        return False
    if datetime.now(KST).isoformat() < until:
        return True
    _GLOBAL_COOLDOWN.pop(symbol, None)
    return False


def _update_ticker_stats(symbol: str, profit: float) -> None:
    """매도 완료 시 전체 에이전트 집계 티커 승률 업데이트."""
    s = _TICKER_STATS.setdefault(symbol, {"wins": 0, "total": 0})
    s["total"] += 1
    if profit > 0:
        s["wins"] += 1
    import time
    if profit < -0.003:
        _RECENT_LOSSES.append((symbol, time.time()))
        if len(_RECENT_LOSSES) > 200:
            _RECENT_LOSSES.pop(0)


def _is_cluster_stop() -> bool:
    """최근 30분 안에 5회 이상 손절 → 전체 시장 위기 → 신규 매수 전면 차단."""
    import time
    now = time.time()
    recent = [ts for _, ts in _RECENT_LOSSES if now - ts < 1800]
    return len(recent) >= 5


async def _refresh_upbit_warning_tickers() -> None:
    """업비트 유의종목 경보(market_event.warning=true) 목록을 1시간마다 갱신."""
    global _UPBIT_WARNING_TICKERS, _UPBIT_WARNING_LAST_UPDATE
    import time as _t
    if _t.time() - _UPBIT_WARNING_LAST_UPDATE < 3600:
        return
    try:
        import httpx
        async with httpx.AsyncClient(timeout=8.0) as _c:
            _r = await _c.get("https://api.upbit.com/v1/market/all?isDetails=true")
            _r.raise_for_status()
            _markets = _r.json()
        _warn = {
            m["market"] for m in _markets
            if m.get("market_event", {}).get("warning", False)
        }
        _UPBIT_WARNING_TICKERS = _warn
        _UPBIT_WARNING_LAST_UPDATE = _t.time()
        if _warn:
            logger.info("[유의종목] 업비트 경보 %d개 갱신: %s", len(_warn), sorted(_warn)[:10])
    except Exception as e:
        logger.debug("[유의종목] 경보 갱신 실패: %s", e)


def _is_blacklisted(symbol: str, agent) -> bool:
    """정적 블랙리스트 + 글로벌 동적 저승률 + 업비트 유의종목 경보 차단."""
    if symbol in _TICKER_BLACKLIST:
        return True
    if symbol in _STOCK_QUALITY_BLACKLIST:
        return True
    if symbol in _COIN_QUALITY_BLACKLIST:
        return True
    if symbol in _UPBIT_WARNING_TICKERS:
        return True
    # 글로벌 집계 기준 동적 차단 (인메모리 30개 한도 문제 해소)
    s = _TICKER_STATS.get(symbol)
    if s and s["total"] >= 5:
        if s["wins"] / s["total"] < 0.25:
            return True
    # 폴백: 에이전트 recent_trades 기반 (서버 재시작 직후)
    ticker_sells = [
        t for t in agent.recent_trades
        if t.get("ticker") == symbol and t.get("action") == "SELL"
    ]
    if len(ticker_sells) >= 3:
        win_cnt = sum(1 for t in ticker_sells if (t.get("profit_rate") or 0) > 0)
        if win_cnt / len(ticker_sells) < 0.25:
            return True
    return False


def _is_cooldown(symbol: str, agent) -> bool:
    """손절 후 30분 쿨다운 (에이전트 개별)."""
    until = agent._cooldown_tickers.get(symbol)
    if not until:
        return False
    now_str = datetime.now(KST).isoformat()
    if now_str < until:
        return True
    agent._cooldown_tickers.pop(symbol, None)
    return False


def _set_cooldown(symbol: str, agent) -> None:
    """손절 확정 시 해당 에이전트 30분 쿨다운 등록."""
    until = (datetime.now(KST) + timedelta(minutes=30)).isoformat()
    agent._cooldown_tickers[symbol] = until


def _compute_r_ratio(trades: list[dict]) -> float:
    """최근 거래 결과에서 R비율(avg_win / avg_loss) 계산."""
    wins  = [t["profit_rate"] for t in trades if (t.get("profit_rate") or 0) > 0]
    losses = [abs(t["profit_rate"]) for t in trades if (t.get("profit_rate") or 0) < 0]
    if not wins or not losses:
        return 1.0
    return (sum(wins) / len(wins)) / (sum(losses) / len(losses))


_DAILY_LOSS_LIMIT    = 0.03   # 일일 손실 한도 3% (에이전트별 독립 서킷 브레이커)
_PORTFOLIO_KILL_LIMIT = 0.02  # market별 에이전트 평균 일일 손실 2% → BUY 전면 차단
_FEE_COIN  = 0.003   # 업비트 왕복 테이커 0.1%×2 + 평균 슬리피지 0.1%
_FEE_STOCK = 0.0023  # 한국 거래세 0.18% + 증권사 수수료 0.025%×2
_ECE_THRESHOLD = 0.05  # ECE 드리프트 임계값 — 초과 시 재학습 플래그

def _is_daily_loss_exceeded(agent) -> bool:
    """오늘 손실이 DAILY_LOSS_LIMIT(3%)를 넘으면 신규 매수 차단."""
    kst_today = datetime.now(KST).strftime("%Y-%m-%d")
    today_pnl = sum(
        (t.get("profit_rate") or 0)
        for t in agent.recent_trades
        if t.get("traded_at", "")[:10] == kst_today and t.get("action") == "SELL"
    )
    return today_pnl < -_DAILY_LOSS_LIMIT


def _is_portfolio_kill_switch(market: str) -> bool:
    """재설계 후 Donchian 전략 기반으로 교체 예정 — 현재 항상 False."""
    return False


def _is_coin_night_risk() -> bool:
    """코인 심야 극저유동성 시간대 차단 (KST 03~05시만 — 234건 샘플 불충분으로 범위 최소화).

    기존 11시간 차단 → 3시간으로 축소: 거래 빈도 회복 우선.
    """
    h = datetime.now(KST).hour
    return h in {3, 4, 5}


def _is_stock_open_noise() -> bool:
    """주식 개장 첫 30분 (KST 09:00~09:30) — KOSPI 연구: 개장 직후 30분 수익률 음수."""
    now = datetime.now(KST)
    return now.hour == 9 and now.minute < 30
_OHLCV_SEM = asyncio.Semaphore(5)  # 업비트/KIS OHLCV 동시 요청 최대 5개 (429 방지)

# 시장 구조 캐시 (BTC 도미넌스, Fear & Greed): 10분 TTL, 전역 공유
_scheduler_mkt_cache: dict = {}
_scheduler_mkt_expires: float = 0.0


async def _refresh_market_context() -> None:
    """시장 컨텍스트 갱신 — 재설계 후 교체 예정."""
    pass


class TradingScheduler:
    """자동매매 스케줄러.

    add_kis_symbol / add_upbit_ticker 로 감시 종목을 등록하고
    start() 를 호출하면 자동매매가 시작된다.
    """

    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler(timezone=KST)
        self._positions: dict[str, Position] = {}
        self._kis_symbols: list[str] = []
        self._upbit_tickers: list[str] = []
        self._lock = asyncio.Lock()
        self._ml_signals: dict[str, dict] = {}  # {symbol: {"signal": ..., "buy_prob": ..., "news_score": ...}}
        self._use_atr_risk: bool = False  # 에이전트 검증 완료 시 True → 실매매도 ATR 동적 손익 적용
        self._btc_oi_hist:    list[dict] = []  # BTC 선물 OI 히스토리 캐시 (코인 에이전트 전체 공유)
        self._btc_taker_hist: list[dict] = []  # BTC 선물 Taker 비율 히스토리 캐시
        self._btc_ls_hist:    list[dict] = []  # BTC 글로벌 L/S 비율 히스토리 캐시 (코인 전용)
        self._btc_ohlcv_cache: list[dict] = []  # BTC 5분봉 OHLCV 캐시 (ML 게이트 BTC 상관관계용)
        self._obi_snaps: list[float] = []       # BTC 오더북 OBI 스냅샷 (매 5분, 최대 12개 = 60분봉 1개)
        self._stock_train_cache: dict[str, list] = {}  # 최근 틱에서 수집한 주식 OHLCV (재학습 재사용)
        self._kospi_train_cache: list[dict] = []       # 최근 틱 KOSPI OHLCV (재학습 재사용)
        # DCA 분할매수 상태: {symbol: {"stage": 1~3, "total_budget": float}}
        # stage 1=1차완료, 2=2차완료, 3=3차완료(전량매수)
        self._dca_state: dict[str, dict] = {}
        # 실제 포지션 부분 청산 상태 (Upbit/KIS 실물)
        self._partial_tp_state: dict[str, dict] = {}  # ticker → {"target": price, "done": bool}
        # 매수 진행 중 심볼 추적 (TOCTOU 중복매수 방지: 주문 후 포지션 등록 전 간격 보호)
        self._pending_buys: set[str] = set()
        # KOSPI MIM (Morning Intraday Momentum): 개장 30분 방향 → 당일 필터
        self._morning_direction: int = 0      # +1=상승, -1=하락, 0=미결정
        self._morning_direction_date: str = ""
        # 외국인 수급 캐시 (5분 TTL): {symbol: (data_dict, timestamp)}
        self._investor_cache: dict[str, tuple[dict, float]] = {}

    # ── 종목 관리 ─────────────────────────────────────────────────

    def add_kis_symbol(self, symbol: str) -> None:
        if symbol not in self._kis_symbols:
            self._kis_symbols.append(symbol)
            logger.info("KIS 감시 종목 추가: %s", symbol)

    def remove_kis_symbol(self, symbol: str) -> None:
        self._kis_symbols = [s for s in self._kis_symbols if s != symbol]

    def add_upbit_ticker(self, ticker: str) -> None:
        if ticker not in self._upbit_tickers:
            self._upbit_tickers.append(ticker)
            logger.info("Upbit 감시 티커 추가: %s", ticker)

    def remove_upbit_ticker(self, ticker: str) -> None:
        self._upbit_tickers = [t for t in self._upbit_tickers if t != ticker]

    async def _refresh_momentum_tickers(self) -> None:
        """30분마다 24h 상승률+거래대금 기반으로 실매매 종목 자동 교체."""
        from backend.api import upbit as _upbit
        try:
            new_tickers = await _upbit.get_momentum_tickers(n=7)
            old_set = set(self._upbit_tickers)
            new_set = set(new_tickers)
            added   = new_set - old_set
            removed = old_set - new_set
            self._upbit_tickers = new_tickers
            if added or removed:
                logger.warning("[모멘텀] 종목 교체 +%s -%s → %s", sorted(added), sorted(removed), new_tickers)
            else:
                logger.info("[모멘텀] 종목 유지: %s", new_tickers)
        except Exception as e:
            logger.warning("[모멘텀] 종목 갱신 실패: %s", e)

    def get_positions(self) -> dict[str, Position]:
        """현재 보유 포지션 스냅샷 반환."""
        return dict(self._positions)

    def get_ml_signals(self) -> dict[str, dict]:
        """최근 ML 신호 스냅샷 반환."""
        return dict(self._ml_signals)

    # ── 스케줄러 생명주기 ──────────────────────────────────────────

    async def restore_positions(self) -> None:
        """DB에서 포지션 복구 후 거래소 실잔고 비교로 좀비 포지션 제거."""
        saved = await load_all_positions()
        async with self._lock:
            for symbol, (_, pos) in saved.items():
                if symbol not in self._positions:
                    self._positions[symbol] = pos

        # ── 좀비 포지션 검증 (서버 재시작 사이 청산된 포지션 제거) ──
        await self._validate_positions()

        # ── 종가매매 포지션 감시 복구: 재시작 후 _kis_symbols에 없어서 오전 청산 못하는 버그 방지 ──
        async with self._lock:
            for symbol, pos in self._positions.items():
                if getattr(pos, "strategy", None) == "jongga_scanner" and symbol not in self._kis_symbols:
                    self._kis_symbols.append(symbol)
                    logger.info("[restore] 종가매매 포지션 감시 복구: %s", symbol)

        # ── 에이전트 stats 복구 (잔액·거래수·승률·is_active·buy_threshold) ──
        await self._restore_agent_stats()

    async def _restore_agent_stats(self) -> None:
        """재설계 후 Donchian 전략 상태 복구로 교체 예정."""
        pass

    async def _validate_positions(self) -> None:
        """거래소 실잔고와 DB 포지션 비교 — 불일치 포지션(좀비) 자동 제거."""
        zombies: list[str] = []

        # 업비트 코인 좀비 검증
        try:
            if settings.upbit_access_key:
                bal = await upbit.get_balance()
                holdings = {
                    h["ticker"]: float(h.get("balance", 0))
                    for h in bal.get("holdings", [])
                }
                async with self._lock:
                    for symbol, pos in list(self._positions.items()):
                        if not symbol.startswith("KRW-"):
                            continue
                        currency = symbol.replace("KRW-", "")
                        actual_qty = holdings.get(currency, 0.0)
                        if actual_qty < pos.qty * 0.9:  # 10% 이상 차이 → 좀비
                            zombies.append(symbol)
        except Exception:
            logger.warning("[좀비검증] 업비트 잔고 조회 실패, 건너뜀")

        # KIS 주식 좀비 검증
        try:
            if settings.kis_app_key and settings.kis_app_key != "test":
                kis_bal = await kis.get_balance()
                kis_holdings = {h["symbol"]: int(h.get("qty", 0)) for h in kis_bal.get("holdings", [])}
                async with self._lock:
                    for symbol, pos in list(self._positions.items()):
                        if symbol.startswith("KRW-"):
                            continue
                        actual_qty = kis_holdings.get(symbol, 0)
                        if actual_qty < pos.qty * 0.9:  # 10% 이상 차이 → 좀비
                            zombies.append(symbol)
        except Exception:
            logger.warning("[좀비검증] KIS 잔고 조회 실패, 건너뜀")

        for symbol in zombies:
            logger.warning("[좀비포지션] %s DB에 있으나 실잔고 없음 → 제거", symbol)
            async with self._lock:
                self._positions.pop(symbol, None)
                self._partial_tp_state.pop(symbol, None)
            await delete_position(symbol)
            sim_log.push(symbol, f"좀비 포지션 제거 (서버 재시작 사이 청산된 것으로 추정)", "SELL")

    def start(self) -> None:
        """스케줄러 시작. FastAPI lifespan 에서 호출."""
        # KIS: 평일 09:00~15:59 매분 (15:30 이후는 _kis_tick 내부에서 스킵)
        self._scheduler.add_job(
            self._kis_tick,
            CronTrigger(day_of_week="mon-fri", hour="9-15", minute="*", timezone=KST),
            id="kis_tick",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # KIS: 15:20 변동성 돌파 EOD 강제 매도
        self._scheduler.add_job(
            self._kis_eod_sell,
            CronTrigger(day_of_week="mon-fri", hour=15, minute=20, timezone=KST),
            id="kis_eod",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # 종가매매 스캐너: 14:50, 14:55 KST (평일)
        self._scheduler.add_job(
            self._jongga_scanner_tick,
            CronTrigger(day_of_week="mon-fri", hour=14, minute="50,55", timezone=KST),
            id="jongga_scanner",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # Upbit: 24/7 5분마다
        self._scheduler.add_job(
            self._upbit_tick,
            CronTrigger(minute="*/5", timezone=KST),
            id="upbit_tick",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # 백테스트 일일 리포트: 매일 08:00 KST (텔레그램 발송)
        self._scheduler.add_job(
            self._daily_report,
            CronTrigger(hour=8, minute=0, timezone=KST),
            id="daily_report",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # 포트폴리오 일별 스냅샷: 매일 16:00 KST (장 마감 30분 후)
        self._scheduler.add_job(
            self._portfolio_snapshot,
            CronTrigger(hour=16, minute=0, timezone=KST),
            id="portfolio_snapshot",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # 일일 초기화: 매일 00:00 KST — day_start_balance 스냅샷 + 동적 블랙리스트 업데이트
        self._scheduler.add_job(
            self._daily_reset,
            CronTrigger(hour=0, minute=0, timezone=KST),
            id="daily_reset",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # BTC 도미넌스 + Fear & Greed 갱신: 10분마다 (코인 보유 포지션 청산 판단용)
        self._scheduler.add_job(
            _refresh_market_context,
            CronTrigger(minute="*/10", timezone=KST),
            id="market_context",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        # 모멘텀 기반 종목 자동 교체: 30분마다 24h 상승률+거래대금 상위 7개로 갱신
        self._scheduler.add_job(
            self._refresh_momentum_tickers,
            CronTrigger(minute="*/30", timezone=KST),
            id="momentum_refresh",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )

        # 기본 코인 임시 등록 (첫 모멘텀 갱신 전까지 실매매 가능하도록)
        _default_coins = ["KRW-BTC", "KRW-ETH", "KRW-XRP", "KRW-SOL", "KRW-DOGE",
                          "KRW-ADA", "KRW-AVAX", "KRW-DOT", "KRW-LINK", "KRW-POL"]
        for _c in _default_coins:
            self.add_upbit_ticker(_c)

        self._scheduler.start()
        logger.info(
            "스케줄러 시작 | KIS: %s | Upbit: %s",
            self._kis_symbols,
            self._upbit_tickers,
        )
        # 시작 직후 즉시 갱신 (첫 cron 전에 초기값 0.0 방지)
        import asyncio as _asyncio
        _t1 = _asyncio.create_task(self._refresh_momentum_tickers())
        _t1.add_done_callback(lambda t: logger.warning("[Scheduler] 모멘텀 갱신 예외: %s", t.exception()) if t.exception() else None)
        _t2 = _asyncio.create_task(_refresh_market_context())  # Fear&Greed, BTC 도미넌스 즉시 초기화
        _t2.add_done_callback(lambda t: logger.warning("[Scheduler] 시장컨텍스트 갱신 예외: %s", t.exception()) if t.exception() else None)

    def stop(self) -> None:
        """스케줄러 중지. FastAPI lifespan shutdown 에서 호출."""
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
        logger.info("스케줄러 중지")

    # ── KIS 틱 ────────────────────────────────────────────────────

    async def _kis_tick(self) -> None:
        now = datetime.now(KST)
        # 장 마감(15:30) 이후 tick 무시 — cron hour="9-15" 이므로 15:30~15:59 구간 방어
        if now.hour == 15 and now.minute >= 30:
            return

        for symbol in list(self._kis_symbols):
            try:
                await self._process_kis_symbol(symbol)
            except Exception:
                logger.exception("[KIS][%s] 틱 처리 중 예외", symbol)

    async def _process_kis_symbol(self, symbol: str) -> None:
        price_data = await kis.get_price(symbol)
        current_price = float(price_data["current_price"])

        async with self._lock:
            position = self._positions.get(symbol)

        # ── 포지션 보유 중 ──
        if position is not None:
            # 종가매매 포지션: 다음날 오전 09:05~09:30 자동 청산
            if position.strategy == "jongga_scanner":
                _now = datetime.now(KST)
                if _now.hour == 9 and 5 <= _now.minute <= 30:
                    _entry_date = position.opened_at[:10]
                    _today = _now.strftime("%Y-%m-%d")
                    if _entry_date < _today:  # 전날 매수한 포지션만
                        _unreal = (current_price - position.entry_price) / position.entry_price
                        _exit_reason = "JONGGA_AM_EXIT" if _unreal >= -0.02 else "JONGGA_AM_STOPLOSS"
                        logger.info("[종가스캐너][%s] 오전 자동청산 수익률 %.2f%% → %s", symbol, _unreal * 100, _exit_reason)
                        await self._execute_kis_sell(symbol, position, _exit_reason, current_price)
                        # 임시 등록된 감시 종목 해제
                        self.remove_kis_symbol(symbol)
                        return

            exit_signal = RiskManager.tick(position, current_price)
            if exit_signal.should_exit:
                await self._execute_kis_sell(symbol, position, exit_signal.reason, current_price)
                if position.strategy == "jongga_scanner":
                    self.remove_kis_symbol(symbol)
                return

            # MA/RSI 전략 청산 신호 확인 (5분봉)
            _kis_pos_ohlcv: list[dict] | None = None
            if position.strategy in ("moving_average", "rsi"):
                _kis_pos_ohlcv = await kis.get_minute_ohlcv(symbol, interval_min=5, count=300)
                sell = self._check_strategy_sell(_kis_pos_ohlcv, position.strategy)
                if sell is not None and sell.is_sell:
                    await self._execute_kis_sell(symbol, position, "STRATEGY_SELL", current_price)
                    return

            # DCA 2/3차 추가매수 체크 (가격 하락 + RSI 과매도 동시 충족 시만)
            dca = self._dca_state.get(symbol)
            if dca:
                drop = (current_price - position.entry_price) / position.entry_price
                if _kis_pos_ohlcv is None:
                    try:
                        _kis_pos_ohlcv = await kis.get_minute_ohlcv(symbol, interval_min=5, count=50)
                    except Exception:
                        _kis_pos_ohlcv = []
                _rsi = self._quick_rsi(_kis_pos_ohlcv)
                _oversold = _rsi < 40  # RSI 40 미만 = 과매도 구간 (물타기 적합)
                if dca["stage"] == 1 and drop <= -0.015 and _oversold:
                    await self._execute_kis_dca_add(symbol, current_price, position, 2, 0.35)
                elif dca["stage"] == 2 and drop <= -0.030 and _oversold:
                    await self._execute_kis_dca_add(symbol, current_price, position, 3, 0.25)
            return

        # ── 포지션 없음: 매수 신호 탐색 (5분봉 전략 + 15분봉 ML 게이트) ──
        ohlcv_5min = await kis.get_minute_ohlcv(symbol, interval_min=5, count=300)
        result, strategy_name = self._run_kis_strategies(ohlcv_5min, current_price)
        if result.is_buy:
            try:
                ohlcv_ml = await kis.get_minute_ohlcv(symbol, interval_min=15, count=200)
            except Exception:
                ohlcv_ml = ohlcv_5min
            try:
                _ohlcv_60m = await kis.get_minute_ohlcv(symbol, interval_min=60, count=200)
            except Exception:
                _ohlcv_60m = ohlcv_ml
            ml_ok = await self._check_ml_gate(
                symbol, ohlcv_ml, market="stock",
                ohlcv_by_interval={15: ohlcv_ml, 60: _ohlcv_60m},
            )
            if ml_ok:
                sim_log.push(symbol, f"{strategy_name}+5분봉ML — {result.reason} @ {current_price:,.0f}원", "BUY")
                await self._execute_kis_buy(symbol, current_price, result, strategy_name)
            else:
                sim_log.push(symbol, f"{strategy_name} 신호 있으나 ML 차단 @ {current_price:,.0f}원", "INFO")
        else:
            sim_log.push(symbol, f"분석 완료 — 신호없음 @ {current_price:,.0f}원", "INFO")

    def _run_kis_strategies(
        self,
        ohlcv: list,
        current_price: float,
    ) -> tuple[StrategyResult, str]:
        """전략 우선순위: 변동성 돌파 → MA 크로스 → RSI."""
        result = vb_strategy.analyze(ohlcv, current_price, k=settings.volatility_k)
        if result.is_buy:
            return result, "volatility_breakout"

        result = ma_strategy.analyze(ohlcv, ma_short=settings.ma_short, ma_long=settings.ma_long)
        if result.is_buy:
            return result, "moving_average"

        result = rsi_strategy.analyze(
            ohlcv,
            period=settings.rsi_period,
            oversold=settings.rsi_oversold,
            overbought=settings.rsi_overbought,
        )
        return result, "rsi"

    async def _check_ml_gate(
        self,
        symbol: str,
        ohlcv_ml: list,
        market: str = "coin",
        ohlcv_by_interval: "dict | None" = None,
    ) -> bool:
        """재설계 후 Donchian 전략 게이트로 교체 예정 — 현재 항상 통과."""
        return True

    def _check_strategy_sell(
        self,
        ohlcv: list,
        strategy: str,
    ) -> StrategyResult | None:
        """보유 포지션의 전략 기반 청산 신호 확인 (MA 데드크로스 / RSI 과매수)."""
        if strategy == "moving_average":
            return ma_strategy.analyze(ohlcv, ma_short=settings.ma_short, ma_long=settings.ma_long)
        if strategy == "rsi":
            return rsi_strategy.analyze(
                ohlcv,
                period=settings.rsi_period,
                oversold=settings.rsi_oversold,
                overbought=settings.rsi_overbought,
            )
        return None

    @staticmethod
    def _quick_rsi(ohlcv_list: list[dict], period: int = 9) -> float:
        """OHLCV에서 최신 RSI 빠르게 계산 (DCA 과매도 조건 체크용).

        Wilder 평활 EMA 방식. 데이터 부족 시 중립값 50 반환.
        """
        closes = [float(c["close"]) for c in reversed(ohlcv_list)]
        if len(closes) < period + 2:
            return 50.0
        deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
        gains  = [d if d > 0 else 0.0 for d in deltas]
        losses = [-d if d < 0 else 0.0 for d in deltas]
        avg_g = sum(gains[:period]) / period
        avg_l = sum(losses[:period]) / period
        for i in range(period, len(deltas)):
            avg_g = (avg_g * (period - 1) + gains[i]) / period
            avg_l = (avg_l * (period - 1) + losses[i]) / period
        if avg_l == 0:
            return 100.0
        return round(100 - (100 / (1 + avg_g / avg_l)), 2)

    async def _execute_kis_buy(
        self,
        symbol: str,
        current_price: float,
        signal: StrategyResult,
        strategy_name: str,
    ) -> None:
        try:
            # TOCTOU 방지: 포지션 체크 + pending 마킹을 동일 락 안에서 원자적으로
            async with self._lock:
                if symbol in self._positions or symbol in self._pending_buys:
                    logger.warning("[KIS][%s] 중복매수 차단 (포지션 이미 존재 또는 주문 진행 중)", symbol)
                    return
                self._pending_buys.add(symbol)

            try:
                balance = await kis.get_balance()
                cash = float(balance["cash"])
                total_qty = int(RiskManager.calculate_qty(cash, current_price))
                qty = max(1, int(total_qty * 0.40))  # DCA 1차: 총 수량의 40%

                if current_price * qty < 10_000:
                    logger.warning("[KIS][%s] 매수 금액 부족 (%.0f원 < 최소 10,000원)", symbol, current_price * qty)
                    return

                ok, reason = RiskManager.validate_order(cash, current_price, float(qty))
                if not ok:
                    logger.warning("[KIS][%s] 매수 불가: %s", symbol, reason)
                    return

                await kis.place_buy_order(symbol, qty)

                sl_rate = tp_rate = None

                position = RiskManager.open_position(
                    symbol=symbol,
                    entry_price=current_price,
                    qty=float(qty),
                    strategy=strategy_name,
                    is_crypto=False,
                    stop_loss_rate=sl_rate,
                    take_profit_rate=tp_rate,
                )
                async with self._lock:
                    self._positions[symbol] = position
                    self._dca_state[symbol] = {"stage": 1, "total_qty": total_qty, "bought_qty": qty}
                await upsert_position(symbol, "KIS", position)
                await insert_trade(symbol, "KIS", "BUY", float(qty), current_price, strategy_name, signal.reason)
                sim_log.push(symbol, f"매수 체결 {qty}주 @ {current_price:,.0f}원 | 손절 {position.stop_loss_price:,.0f}", "BUY")

                logger.info(
                    "[KIS 매수] %s %d주 @ %,.0f원 | 전략: %s | %s",
                    symbol, qty, current_price, strategy_name, signal.reason,
                )
                await telegram.notify_buy(symbol, float(qty), current_price, strategy_name, signal.reason)
            finally:
                self._pending_buys.discard(symbol)
        except Exception:
            logger.exception("[KIS][%s] 매수 실행 중 예외", symbol)

    async def _execute_kis_sell(
        self,
        symbol: str,
        position: Position,
        reason: str,
        current_price: float,
    ) -> None:
        _saved_dca: dict | None = None
        _order_placed = False
        try:
            # 이중 매도 방지: 락 아래서 포지션 + DCA 상태 원자적 제거
            async with self._lock:
                if symbol not in self._positions:
                    logger.warning("[KIS][%s] 매도 중복 차단 (이미 청산됨)", symbol)
                    return
                _saved_dca = self._dca_state.get(symbol)
                self._positions.pop(symbol)
                self._dca_state.pop(symbol, None)
                self._partial_tp_state.pop(symbol, None)

            qty = max(1, round(position.qty))
            await kis.place_sell_order(symbol, qty)
            _order_placed = True  # 이 시점부터 복구 불가

            profit_rate = (current_price - position.entry_price) / position.entry_price
            logger.info(
                "[KIS 매도] %s %d주 @ %,.0f원 | 수익률 %.2f%% | 사유: %s",
                symbol, qty, current_price, profit_rate * 100, reason,
            )
            _update_ticker_stats(symbol, profit_rate)  # 실제 손절도 클러스터 스탑에 반영
            await insert_trade(symbol, "KIS", "SELL", float(qty), current_price, position.strategy, reason, profit_rate)
            sim_log.push(symbol, f"매도 체결 {qty}주 @ {current_price:,.0f}원 | 수익률 {profit_rate*100:+.2f}% | {reason}", "SELL")
            await telegram.notify_sell(symbol, float(qty), current_price, profit_rate, reason)
            try:
                await delete_position(symbol)
            except Exception:
                logger.exception("[KIS][%s] DB position 삭제 실패 — 다음 재시작 시 좀비 포지션 정리됨", symbol)
        except Exception:
            if not _order_placed:
                # 주문 자체가 실패 → 포지션 복구
                async with self._lock:
                    if symbol not in self._positions:
                        self._positions[symbol] = position
                        if _saved_dca is not None:
                            self._dca_state[symbol] = _saved_dca
            else:
                # 주문 체결 후 DB 기록 실패 → 복구 안 함 (재매도 방지)
                logger.error("[KIS][%s] 매도 체결됐으나 DB 기록 실패 — 수동 확인 필요", symbol)
            logger.exception("[KIS][%s] 매도 실행 중 예외", symbol)

    async def _execute_kis_dca_add(
        self,
        symbol: str,
        current_price: float,
        position: Position,
        next_stage: int,
        qty_ratio: float,
    ) -> None:
        """KIS DCA 추가매수 (2차/3차)."""
        try:
            dca = self._dca_state.get(symbol)
            if not dca:
                return
            add_qty = max(1, int(dca["total_qty"] * qty_ratio))
            if add_qty < 1:
                return

            await kis.place_buy_order(symbol, add_qty)
            # 주문 체결 직후 — 락 안에서 원자적으로 포지션 갱신
            async with self._lock:
                if symbol not in self._positions:
                    return
                dca["stage"] = next_stage
                dca["bought_qty"] = int(dca.get("bought_qty", 0)) + add_qty
                total_cost = position.entry_price * position.qty + current_price * add_qty
                new_qty = position.qty + add_qty
                new_avg = total_cost / new_qty
                position.entry_price = new_avg
                position.qty = new_qty
                position.stop_loss_price = new_avg * (1 + settings.stop_loss_rate)
                position.take_profit_price = new_avg * (1 + settings.take_profit_rate)
                position.highest_price = new_avg
                position.trailing_stop_price = new_avg * (1 - settings.trailing_stop_rate)
                self._positions[symbol] = position
            await upsert_position(symbol, "KIS", position)
            await insert_trade(symbol, "KIS", "BUY", float(add_qty), current_price, position.strategy, f"DCA {next_stage}차")
            sim_log.push(symbol, f"DCA {next_stage}차 {add_qty}주 추가매수 @ {current_price:,.0f}원 | 평균단가 {new_avg:,.0f}원", "BUY")
            logger.info("[KIS DCA %d차] %s %d주 @ %,.0f원 | 평균단가 %,.0f원", next_stage, symbol, add_qty, current_price, new_avg)
            await telegram.notify_buy(symbol, float(add_qty), current_price, position.strategy, f"DCA {next_stage}차 추가매수")
        except Exception:
            logger.exception("[KIS][%s] DCA %d차 추가매수 예외", symbol, next_stage)

    # ── KIS EOD 강제 매도 ────────────────────────────────────────

    async def _kis_eod_sell(self) -> None:
        """15:20 KST - 변동성 돌파 전략 포지션 강제 청산."""
        for symbol in list(self._kis_symbols):
            try:
                async with self._lock:
                    position = self._positions.get(symbol)

                # 변동성 돌파 전략으로 열린 포지션만 EOD 매도 대상
                if position is None or position.strategy != "volatility_breakout":
                    continue

                price_data = await kis.get_price(symbol)
                await self._execute_kis_sell(
                    symbol,
                    position,
                    "EOD_VOLATILITY_BREAKOUT",
                    float(price_data["current_price"]),
                )
            except Exception:
                logger.exception("[KIS][%s] EOD 매도 중 예외", symbol)

    # ── 종가매매 스캐너 ───────────────────────────────────────────

    async def _jongga_scanner_tick(self) -> None:
        """14:50, 14:55 KST — 종가매매 종목 스캔 후 매수."""
        now = datetime.now(KST)
        if now.weekday() >= 5:
            return
        if not (now.hour == 14 and now.minute >= 48):
            return  # 14:48 이전 오발동 방어

        logger.info("[종가스캐너] 스캔 시작 (%02d:%02d KST)", now.hour, now.minute)
        try:
            candidates = await self._scan_jongga_candidates()
        except Exception:
            logger.exception("[종가스캐너] 후보 종목 스캔 실패")
            return

        if not candidates:
            logger.info("[종가스캐너] 조건 충족 종목 없음")
            return

        bought = 0
        for symbol, price_data in candidates:
            if bought >= 2:  # 최대 2종목
                break
            async with self._lock:
                if symbol in self._positions or symbol in self._pending_buys:
                    continue

            try:
                ohlcv_ml = await kis.get_minute_ohlcv(symbol, interval_min=15, count=200)
            except Exception:
                continue

            ml_ok = await self._check_ml_gate(symbol, ohlcv_ml, market="stock",
                                              ohlcv_by_interval={15: ohlcv_ml})
            current_price = float(price_data["current_price"])
            change_rate = float(price_data.get("change_rate", 0))

            if ml_ok:
                from backend.strategies import StrategyResult
                fake_result = StrategyResult(signal="BUY", reason=f"종가스캐너 등락 {change_rate:+.2f}%")
                sim_log.push(symbol, f"[종가스캐너] ML통과 → 매수 @ {current_price:,.0f}원 ({change_rate:+.2f}%)", "BUY")
                await self._execute_kis_buy_jongga(symbol, current_price, fake_result)
                # 매수 성공 여부는 포지션 생성으로 확인 후 감시 등록 (실패 시 일반전략 재매수 방지)
                async with self._lock:
                    if symbol in self._positions:
                        self.add_kis_symbol(symbol)
                        bought += 1
            else:
                sim_log.push(symbol, f"[종가스캐너] ML차단 ({change_rate:+.2f}%)", "INFO")

    async def _scan_jongga_candidates(self) -> list[tuple[str, dict]]:
        """거래량 상위 종목 중 종가매매 조건 충족 종목 반환. [(symbol, price_data)]"""
        volume_top = await kis.get_volume_rank(50)

        results: list[tuple[str, dict]] = []
        checked = 0
        for symbol in volume_top:
            if checked >= 30:
                break
            if symbol in _TICKER_BLACKLIST or symbol in _STOCK_QUALITY_BLACKLIST:
                continue
            async with self._lock:
                if symbol in self._positions:
                    continue  # 이미 보유 중
            checked += 1
            try:
                price_data = await kis.get_price(symbol)
            except Exception:
                continue

            current_price = float(price_data.get("current_price", 0))
            open_price = float(price_data.get("open_price", current_price))
            change_rate = float(price_data.get("change_rate", 0))

            # 양봉 확인 (종가 > 시가)
            if current_price <= open_price:
                continue
            # 등락률 1.5%~9% (과열/약세 제외)
            if not (1.5 <= change_rate <= 9.0):
                continue
            # 윗꼬리 < 몸통의 50% (음봉 선반영 제외)
            high_price = float(price_data.get("high_price", current_price))
            body = current_price - open_price
            upper_shadow = high_price - current_price
            if body > 0 and upper_shadow > body * 0.5:
                continue

            results.append((symbol, price_data))
            if len(results) >= 5:
                break

        logger.info("[종가스캐너] 후보 %d개: %s", len(results), [s for s, _ in results])
        return results

    async def _execute_kis_buy_jongga(
        self,
        symbol: str,
        current_price: float,
        signal,
    ) -> None:
        """종가매매 전용 매수 — strategy='jongga_scanner' 태깅."""
        try:
            async with self._lock:
                if symbol in self._positions or symbol in self._pending_buys:
                    return
                self._pending_buys.add(symbol)
            try:
                balance = await kis.get_balance()
                cash = float(balance["cash"])
                qty = max(1, int(RiskManager.calculate_qty(cash, current_price) * 0.35))

                if current_price * qty < 10_000:
                    logger.warning("[종가스캐너][%s] 매수 금액 부족", symbol)
                    return

                ok, reason = RiskManager.validate_order(cash, current_price, float(qty))
                if not ok:
                    logger.warning("[종가스캐너][%s] 매수 불가: %s", symbol, reason)
                    return

                await kis.place_buy_order(symbol, qty)
                position = RiskManager.open_position(
                    symbol=symbol,
                    entry_price=current_price,
                    qty=float(qty),
                    strategy="jongga_scanner",
                    is_crypto=False,
                    stop_loss_rate=-0.03,   # 3% 손절
                    take_profit_rate=0.05,  # 5% 익절
                )
                async with self._lock:
                    self._positions[symbol] = position
                    # jongga 포지션은 DCA 없음 — dca_state 미등록으로 불필요 API 호출 방지
                await upsert_position(symbol, "KIS", position)
                await insert_trade(symbol, "KIS", "BUY", float(qty), current_price, "jongga_scanner", signal.reason)
                sim_log.push(symbol, f"[종가스캐너] 매수 {qty}주 @ {current_price:,.0f}원", "BUY")
                logger.info("[종가스캐너 매수] %s %d주 @ %,.0f원", symbol, qty, current_price)
                await telegram.notify_buy(symbol, float(qty), current_price, "jongga_scanner", signal.reason)
            finally:
                self._pending_buys.discard(symbol)
        except Exception:
            logger.exception("[종가스캐너][%s] 매수 실행 중 예외", symbol)

    # ── Upbit 틱 ─────────────────────────────────────────────────

    async def _upbit_tick(self) -> None:
        if not settings.upbit_access_key:
            return  # Upbit 키 미설정 시 전체 스킵

        if not settings.is_paper:
            for ticker in list(self._upbit_tickers):
                try:
                    await self._process_upbit_ticker(ticker)
                except Exception:
                    logger.exception("[Upbit][%s] 틱 처리 중 예외", ticker)


    async def _process_upbit_ticker(self, ticker: str) -> None:
        price_data = await upbit.get_price(ticker)
        current_price = float(price_data["current_price"])

        async with self._lock:
            position = self._positions.get(ticker)

        # ── 포지션 보유 중 ──
        if position is not None:
            exit_signal = RiskManager.tick(position, current_price)
            if exit_signal.should_exit:
                await self._execute_upbit_sell(ticker, position, exit_signal.reason, current_price)
                return

            # ── 부분 청산 Scale-out: ATR×1.5 도달 시 40% 선익절 ──
            _pts = self._partial_tp_state.get(ticker)
            if (_pts and not _pts["done"] and current_price >= _pts["target"]):
                await self._execute_upbit_partial_sell(ticker, position, current_price)


            # MA/RSI 전략 기반 청산 (5분봉) — DCA보다 먼저 체크 (청산 시 DCA 스킵)
            _upbit_pos_ohlcv: list[dict] | None = None
            if position.strategy in ("moving_average", "rsi"):
                _upbit_pos_ohlcv = await upbit.get_ohlcv(ticker, interval="minutes/5", count=300)
                sell = self._check_strategy_sell(_upbit_pos_ohlcv, position.strategy)
                if sell is not None and sell.is_sell:
                    await self._execute_upbit_sell(ticker, position, "STRATEGY_SELL", current_price)
                    return

            # DCA 2/3차 추가 매수 체크 (가격 하락 + RSI 과매도 동시 충족 시만)
            dca = self._dca_state.get(ticker)
            if dca:
                drop = (current_price - position.entry_price) / position.entry_price
                if _upbit_pos_ohlcv is None:
                    try:
                        _upbit_pos_ohlcv = await upbit.get_ohlcv(ticker, interval="minutes/5", count=50)
                    except Exception:
                        _upbit_pos_ohlcv = []
                _rsi = self._quick_rsi(_upbit_pos_ohlcv)
                _oversold = _rsi < 40
                if dca["stage"] == 1 and drop <= -0.015 and _oversold:
                    async with self._lock:
                        if ticker not in self._positions:
                            return
                    await self._execute_upbit_dca_add(ticker, current_price, position, 2, 0.35)
                elif dca["stage"] == 2 and drop <= -0.030 and _oversold:
                    async with self._lock:
                        if ticker not in self._positions:
                            return
                    await self._execute_upbit_dca_add(ticker, current_price, position, 3, 0.25)
            return

        # ── 포지션 없음: 매수 신호 탐색 (5분봉) ──
        # 실매매에도 야간 고위험 시간대 차단 적용 (가상매매 _agent_execute와 동일 기준)
        if _is_coin_night_risk():
            return
        ohlcv_5min = await upbit.get_ohlcv(ticker, interval="minutes/5", count=300)
        result, strategy_name = self._run_upbit_strategies(ohlcv_5min, current_price)
        if result.is_buy:
            try:
                ohlcv_ml = await upbit.get_ohlcv(ticker, interval="minutes/60", count=200)
            except Exception:
                ohlcv_ml = ohlcv_5min
            try:
                _ohlcv_15m = await upbit.get_ohlcv(ticker, interval="minutes/15", count=200)
            except Exception:
                _ohlcv_15m = ohlcv_ml
            ml_ok = await self._check_ml_gate(
                ticker, ohlcv_ml, market="coin",
                ohlcv_by_interval={15: _ohlcv_15m, 60: ohlcv_ml},
            )
            if ml_ok:
                sim_log.push(ticker, f"{strategy_name}+5분봉ML — {result.reason} @ {current_price:,.0f}원", "BUY")
                await self._execute_upbit_buy(ticker, current_price, result, strategy_name)
            else:
                sim_log.push(ticker, f"{strategy_name} 신호 있으나 ML 차단 @ {current_price:,.0f}원", "INFO")
        else:
            sim_log.push(ticker, f"분석 완료 — 신호없음 @ {current_price:,.0f}원", "INFO")

    def _run_upbit_strategies(
        self,
        ohlcv: list,
        current_price: float,
    ) -> tuple[StrategyResult, str]:
        """코인: MA 크로스 → RSI.

        변동성 돌파는 EOD 강제 매도가 필요한 전략이라 코인(24/7)에 부적합하므로 제외.
        """
        result = ma_strategy.analyze(ohlcv, ma_short=settings.ma_short, ma_long=settings.ma_long)
        if result.is_buy:
            return result, "moving_average"

        result = rsi_strategy.analyze(
            ohlcv,
            period=settings.rsi_period,
            oversold=settings.rsi_oversold,
            overbought=settings.rsi_overbought,
        )
        return result, "rsi"

    async def _execute_upbit_buy(
        self,
        ticker: str,
        current_price: float,
        signal: StrategyResult,
        strategy_name: str,
    ) -> None:
        try:
            # TOCTOU 방지: 포지션 체크 + pending 마킹을 동일 락 안에서 원자적으로
            async with self._lock:
                if ticker in self._positions or ticker in self._pending_buys:
                    logger.warning("[Upbit][%s] 중복매수 차단 (포지션 이미 존재 또는 주문 진행 중)", ticker)
                    return
                self._pending_buys.add(ticker)

            try:
                balance = await upbit.get_balance()
                krw = float(balance["krw"])
                total_budget = krw * settings.max_position_ratio
                amount_krw = total_budget * 0.40  # DCA 1차: 총 예산의 40%

                if amount_krw < 5_000:
                    logger.warning("[Upbit][%s] 매수 불가: 잔액 부족 (%.0f원)", ticker, krw)
                    return

                # 실매매도 validate_order로 유효성 검사 (KIS와 동일 기준)
                ok, reason = RiskManager.validate_order(krw, current_price, amount_krw / max(current_price, 1))
                if not ok:
                    logger.warning("[Upbit][%s] 매수 불가: %s", ticker, reason)
                    return

                await upbit.place_buy_order(ticker, amount_krw)

                # qty는 추정값 (실제 체결 수량은 주문 체결 후 확정됨)
                qty = amount_krw / current_price

                sl_rate = tp_rate = None

                position = RiskManager.open_position(
                    symbol=ticker,
                    entry_price=current_price,
                    qty=qty,
                    strategy=strategy_name,
                    is_crypto=True,
                    stop_loss_rate=sl_rate,
                    take_profit_rate=tp_rate,
                )
                async with self._lock:
                    self._positions[ticker] = position
                    self._dca_state[ticker] = {"stage": 1, "total_budget": total_budget}
                    # 부분 청산 1차 목표가 (ATR×1.5)
                    if sl_rate is not None and sl_rate != 0:
                        _atr_est = abs(sl_rate) / 1.5  # sl_rate = -(atr*1.5) 역산
                        self._partial_tp_state[ticker] = {
                            "target": current_price * (1 + _atr_est * 1.5),
                            "done": False,
                        }
                await upsert_position(ticker, "UPBIT", position)
                await insert_trade(ticker, "UPBIT", "BUY", qty, current_price, strategy_name, signal.reason)
                sim_log.push(ticker, f"매수 체결 {qty:.6f} @ {current_price:,.0f}원 | 손절 {position.stop_loss_price:,.0f}", "BUY")

                logger.info(
                    "[Upbit 매수] %s %.8f @ %.0f원 | 전략: %s | %s",
                    ticker, qty, current_price, strategy_name, signal.reason,
                )
                await telegram.notify_buy(ticker, qty, current_price, strategy_name, signal.reason, is_crypto=True)
            finally:
                self._pending_buys.discard(ticker)
        except Exception:
            logger.exception("[Upbit][%s] 매수 실행 중 예외", ticker)

    async def _execute_upbit_dca_add(
        self,
        ticker: str,
        current_price: float,
        position: Position,
        next_stage: int,
        budget_ratio: float,
    ) -> None:
        """DCA 추가 매수 (2차 35% / 3차 25%). 평균 단가 갱신 후 DB 업데이트."""
        try:
            dca = self._dca_state.get(ticker)
            if not dca:
                return
            add_krw = dca["total_budget"] * budget_ratio
            if add_krw < 5_000:
                return

            await upbit.place_buy_order(ticker, add_krw)
            add_qty = add_krw / current_price
            # 주문 체결 직후 — 락 안에서 원자적으로 포지션 갱신
            async with self._lock:
                if ticker not in self._positions:
                    return
                dca["stage"] = next_stage
                total_cost = position.entry_price * position.qty + current_price * add_qty
                new_qty    = position.qty + add_qty
                new_avg    = total_cost / new_qty
                position.entry_price        = new_avg
                position.qty                = new_qty
                position.stop_loss_price    = new_avg * (1 + settings.stop_loss_rate)
                position.take_profit_price  = new_avg * (1 + settings.take_profit_rate)
                position.highest_price       = new_avg
                position.trailing_stop_price = new_avg * (1 - settings.trailing_stop_rate)
                self._positions[ticker] = position
            await upsert_position(ticker, "UPBIT", position)
            await insert_trade(ticker, "UPBIT", "BUY", add_qty, current_price, position.strategy, f"DCA {next_stage}차")
            sim_log.push(ticker, f"DCA {next_stage}차 {add_qty:.6f} @ {current_price:,.0f}원 | 평균단가 {new_avg:,.0f}원", "BUY")
            await telegram.notify_buy(ticker, add_qty, current_price, position.strategy, f"DCA {next_stage}차 추가매수 | 평균단가 {new_avg:,.0f}원", is_crypto=True)
        except Exception:
            logger.exception("[Upbit][%s] DCA %d차 추가매수 실패", ticker, next_stage)

    async def _execute_upbit_partial_sell(
        self,
        ticker: str,
        position: Position,
        current_price: float,
    ) -> None:
        """Upbit 실제 포지션 부분 청산 (40%). ATR×1.5 도달 시 선익절, 나머지 홀딩."""
        try:
            # sell_qty를 락 아래서 결정 → await 사이 DCA 추가에 의한 qty 불일치 방지
            async with self._lock:
                if ticker not in self._positions:
                    return
                sell_qty = self._positions[ticker].qty * 0.40
            if sell_qty * current_price < 5_000:
                return
            await upbit.place_sell_order(ticker, sell_qty)
            profit_rate = (current_price - position.entry_price) / position.entry_price
            async with self._lock:
                if ticker not in self._positions:
                    return
                self._positions[ticker].qty -= sell_qty
                position = self._positions[ticker]
                _pts = self._partial_tp_state.get(ticker)
                if _pts:
                    _pts["done"] = True
            await upsert_position(ticker, "UPBIT", position)
            await insert_trade(ticker, "UPBIT", "SELL_PARTIAL", sell_qty, current_price,
                               position.strategy, f"부분청산40% +{profit_rate*100:.1f}%")
            sim_log.push(ticker,
                f"[부분청산40%] {sell_qty:.6f} @ {current_price:,.0f}원 +{profit_rate*100:.1f}%", "BUY")
            await telegram.notify_message(
                f"🔀 <b>부분청산(40%)</b> {ticker}\n"
                f"매도: {sell_qty:.6f} @ {current_price:,.0f}원\n"
                f"수익: +{profit_rate*100:.1f}% | 잔여 {position.qty:.6f} 홀딩 중"
            )
        except Exception:
            logger.exception("[Upbit][%s] 부분청산 실패", ticker)

    async def _execute_upbit_sell(
        self,
        ticker: str,
        position: Position,
        reason: str,
        current_price: float,
    ) -> None:
        _saved_dca_upbit: dict | None = None
        _order_placed = False
        try:
            # 이중 매도 방지: 락 아래서 포지션 + DCA 상태 원자적 제거
            async with self._lock:
                if ticker not in self._positions:
                    logger.warning("[Upbit][%s] 매도 중복 차단 (이미 청산됨)", ticker)
                    return
                _saved_dca_upbit = self._dca_state.get(ticker)
                self._positions.pop(ticker)
                self._dca_state.pop(ticker, None)
                self._partial_tp_state.pop(ticker, None)

            await upbit.place_sell_order(ticker, position.qty)
            _order_placed = True  # 이 시점부터 복구 불가

            profit_rate = (current_price - position.entry_price) / position.entry_price
            logger.info(
                "[Upbit 매도] %s %.8f @ %.0f원 | 수익률 %.2f%% | 사유: %s",
                ticker, position.qty, current_price, profit_rate * 100, reason,
            )
            _update_ticker_stats(ticker, profit_rate)  # 실제 손절도 클러스터 스탑에 반영
            await insert_trade(ticker, "UPBIT", "SELL", position.qty, current_price, position.strategy, reason, profit_rate)
            sim_log.push(ticker, f"매도 체결 {position.qty:.6f} @ {current_price:,.0f}원 | 수익률 {profit_rate*100:+.2f}% | {reason}", "SELL")
            await telegram.notify_sell(ticker, position.qty, current_price, profit_rate, reason, is_crypto=True)
            try:
                await delete_position(ticker)
            except Exception:
                logger.exception("[Upbit][%s] DB position 삭제 실패 — 다음 재시작 시 좀비 포지션 정리됨", ticker)
        except Exception:
            if not _order_placed:
                # 주문 자체가 실패 → 포지션 복구
                async with self._lock:
                    if ticker not in self._positions:
                        self._positions[ticker] = position
                        if _saved_dca_upbit is not None:
                            self._dca_state[ticker] = _saved_dca_upbit
            else:
                # 주문 체결 후 DB 기록 실패 → 복구 안 함 (재매도 방지)
                logger.error("[Upbit][%s] 매도 체결됐으나 DB 기록 실패 — 수동 확인 필요", ticker)
            logger.exception("[Upbit][%s] 매도 실행 중 예외", ticker)


    async def _daily_report(self) -> None:
        """매일 08:00 — 주요 종목 백테스트 리포트 텔레그램 발송."""
        try:
            await send_daily_report()
        except Exception:
            logger.exception("[리포트] 일일 리포트 실행 중 예외")

    async def _portfolio_snapshot(self) -> None:
        """매일 16:00 KST — KIS + 업비트 총자산 스냅샷 저장."""
        from backend.core.portfolio_snapshot import take_snapshot
        try:
            result = await take_snapshot()
            logger.info("[포트폴리오] 스냅샷 저장: 총 %.0f원", result["total_value"])
        except Exception:
            logger.exception("[포트폴리오] 스냅샷 저장 실패")

    async def _daily_reset(self) -> None:
        """매일 00:00 KST — 일일 초기화 (재설계 후 채워질 예정)."""
        logger.info("[일일리셋] 완료")

    def get_agents_snapshot(self, active_only: bool = False) -> list[dict]:
        """에이전트 스냅샷 — 재설계 후 Donchian 전략 상태로 교체 예정."""
        return []


# 싱글톤 인스턴스 — FastAPI main.py 에서 import 해서 사용
scheduler = TradingScheduler()
