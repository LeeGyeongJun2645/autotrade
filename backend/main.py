"""FastAPI 메인 앱 — Donchian 채널 앙상블 전략 (SSRN 5209907).

엔드포인트 목록:
    GET  /health                 서버·모드 상태
    GET  /mode                   거래 모드 + 전략 정보
    GET  /balance/kis            KIS 잔고 + 보유 종목
    GET  /balance/upbit          업비트 잔고 + 보유 코인
    GET  /price/kis/{symbol}     KIS 현재가
    GET  /price/upbit/{ticker}   업비트 현재가
    GET  /positions              현재 보유 포지션 목록
    GET  /symbols                감시 종목 목록
    POST /symbols/kis            KIS 감시 종목 추가
    DELETE /symbols/kis/{symbol} KIS 감시 종목 삭제
    POST /symbols/upbit          업비트 감시 티커 추가
    DELETE /symbols/upbit/{ticker} 업비트 감시 티커 삭제
    GET  /strategy/signals       최근 Donchian 신호 스냅샷
    GET  /trades                 거래 내역 조회
    GET  /scheduler/status       스케줄러 상태
    POST /scheduler/start        스케줄러 시작
    POST /scheduler/stop         스케줄러 중지
    POST /backtest               Donchian 백테스트 실행
    POST /scan/kis               KIS 종목 다중 스크리닝
    GET  /portfolio/history      포트폴리오 히스토리
    POST /portfolio/snapshot     포트폴리오 스냅샷 저장
    POST /report/daily           일일 리포트 발송
    GET  /stream                 SSE — 포지션·신호·로그 실시간 스트리밍
"""

import asyncio
import json
import logging
import logging.handlers
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Header, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from backend.api import kis, telegram, upbit
from backend.backtest.engine import SUPPORTED_STRATEGIES, run_backtest
from backend.config import settings
from backend.core.daily_report import send_daily_report
from backend.core.paper_ledger import get_paper_balance, init_paper_ledger
from backend.core.scheduler import scheduler
from backend.core import sim_log
from backend.db.database import init_db
from backend.models.trade import get_trades

_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
_LOG_DIR.mkdir(exist_ok=True)


def _json_default(obj):
    """numpy scalar 등 기본 직렬화 불가 타입 → Python 기본형으로 변환."""
    import math
    try:
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            v = float(obj)
            return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

_fmt = logging.Formatter(
    "%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_file_handler = logging.handlers.TimedRotatingFileHandler(
    _LOG_DIR / "autotrade.log",
    when="midnight",      # 매일 자정에 새 파일
    backupCount=30,       # 30일치 보관
    encoding="utf-8",
)
_file_handler.setFormatter(_fmt)
_file_handler.suffix = "%Y-%m-%d"

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_fmt)

logging.basicConfig(level=logging.INFO, handlers=[_console_handler, _file_handler])
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    await init_db()
    await init_paper_ledger()
    await scheduler.restore_positions()
    scheduler.start()
    logger.info("AutoTrade 서버 시작 (모드: %s)", settings.trade_mode)
    await telegram.notify_server_start(settings.trade_mode)
    yield
    scheduler.stop()
    await telegram.notify_server_stop()
    logger.info("AutoTrade 서버 종료")


app = FastAPI(
    title="AutoTrade API",
    version="1.0.0",
    description="주식+코인 자동매매 시스템 (KIS + Upbit)",
    lifespan=lifespan,
)

_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _DIST.exists():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard():
        return FileResponse(_DIST / "index.html")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 관리자 인증 의존성 ───────────────────────────────────────────

async def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """ADMIN_API_KEY가 설정된 경우 X-Admin-Token 헤더 검증."""
    key = settings.admin_api_key
    if not key:
        return  # 키 미설정 시 보호 비활성화 (개발 환경)
    if x_admin_token != key:
        raise HTTPException(status_code=401, detail="인증 필요 — X-Admin-Token 헤더를 확인하세요.")


# ── 요청 모델 ────────────────────────────────────────────────────

class SymbolRequest(BaseModel):
    symbol: str  # KIS 종목코드 (예: '005930')


class TickerRequest(BaseModel):
    ticker: str  # 업비트 마켓 코드 (예: 'KRW-BTC')


class BacktestRequest(BaseModel):
    strategy: Literal["volatility_breakout", "moving_average", "rsi", "donchian"]
    symbol: str | None = None
    ticker: str | None = None
    count: int = Field(default=200, ge=1, le=2000)  # donchian 최대 기간 110 + 버퍼
    initial_cash: float = Field(default=10_000_000, gt=0)


# ── 헬스 체크 ────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    """서버 상태 및 거래 모드 확인."""
    return {
        "status": "ok",
        "mode": settings.trade_mode,
        "is_paper": settings.is_paper,
    }


@app.get("/mode", tags=["System"])
async def get_mode():
    """거래 모드 + 전략 정보 조회."""
    return {
        "trade_mode": settings.trade_mode,
        "is_paper": settings.is_paper,
        "strategy": "donchian_ensemble",
        "kis_periods": [20, 55, 110],
        "upbit_periods": [10, 20, 55],
        "kis_symbols": scheduler._kis_symbols,
        "upbit_tickers": scheduler._upbit_tickers,
        "position_count": len(scheduler.get_positions()),
    }


# ── 잔고 조회 ────────────────────────────────────────────────────

@app.get("/balance/kis", tags=["Balance"], dependencies=[Depends(require_admin)])
async def get_kis_balance():
    """KIS 주문 가능 예수금 + 보유 종목 조회."""
    try:
        return await kis.get_balance()
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/balance/upbit", tags=["Balance"], dependencies=[Depends(require_admin)])
async def get_upbit_balance():
    """업비트 KRW 잔고 + 보유 코인 조회."""
    if not settings.upbit_access_key:
        raise HTTPException(status_code=503, detail="업비트 API 키 미설정")
    try:
        return await upbit.get_balance()
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


# ── 현재가 조회 ──────────────────────────────────────────────────

@app.get("/stock-names", tags=["Price"])
async def stock_names():
    """KIS 거래량 상위 종목의 종목코드 → 한글 종목명 매핑 반환."""
    return kis.get_stock_names()


@app.get("/price/kis/{symbol}", tags=["Price"])
async def get_kis_price(symbol: str):
    """KIS 국내 주식 현재가 조회.

    Args:
        symbol: 종목코드 6자리 (예: 005930)
    """
    try:
        return await kis.get_price(symbol)
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/price/upbit/{ticker}", tags=["Price"])
async def get_upbit_price(ticker: str):
    """업비트 코인 현재가 조회.

    Args:
        ticker: 마켓 코드 (예: KRW-BTC)
    """
    try:
        return await upbit.get_price(ticker)
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


# ── 포지션 조회 ──────────────────────────────────────────────────

@app.get("/positions", tags=["Positions"])
async def get_positions():
    """현재 보유 중인 모든 포지션 반환.

    Returns:
        { "symbol": { entry_price, qty, stop_loss_price, ... } }
    """
    positions = scheduler.get_positions()
    return {symbol: asdict(pos) for symbol, pos in positions.items()}


# ── 감시 종목 관리 ───────────────────────────────────────────────

@app.get("/symbols", tags=["Symbols"])
async def get_symbols():
    """현재 감시 중인 KIS 종목 + 업비트 티커 목록."""
    return {
        "kis": scheduler._kis_symbols,
        "upbit": scheduler._upbit_tickers,
    }


@app.post("/symbols/kis", status_code=201, tags=["Symbols"], dependencies=[Depends(require_admin)])
async def add_kis_symbol(body: SymbolRequest):
    """KIS 감시 종목 추가.

    다음 틱부터 전략 분석 및 리스크 관리 대상에 포함된다.
    """
    scheduler.add_kis_symbol(body.symbol)
    return {"added": body.symbol, "kis_symbols": scheduler._kis_symbols}


@app.delete("/symbols/kis/{symbol}", tags=["Symbols"], dependencies=[Depends(require_admin)])
async def remove_kis_symbol(symbol: str):
    """KIS 감시 종목 삭제 (보유 포지션은 유지됨)."""
    scheduler.remove_kis_symbol(symbol)
    return {"removed": symbol, "kis_symbols": scheduler._kis_symbols}


@app.post("/symbols/upbit", status_code=201, tags=["Symbols"], dependencies=[Depends(require_admin)])
async def add_upbit_ticker(body: TickerRequest):
    """업비트 감시 티커 추가."""
    scheduler.add_upbit_ticker(body.ticker)
    return {"added": body.ticker, "upbit_tickers": scheduler._upbit_tickers}


@app.delete("/symbols/upbit/{ticker}", tags=["Symbols"], dependencies=[Depends(require_admin)])
async def remove_upbit_ticker(ticker: str):
    """업비트 감시 티커 삭제 (보유 포지션은 유지됨)."""
    scheduler.remove_upbit_ticker(ticker)
    return {"removed": ticker, "upbit_tickers": scheduler._upbit_tickers}


# ── 전략 신호 조회 ───────────────────────────────────────────────

@app.get("/strategy/signals", tags=["Strategy"])
async def get_strategy_signals():
    """Donchian 앙상블 신호 스냅샷 — 코인별 9기간 중 n개 롱 + 트레일링 스탑 + 목표 비중."""
    raw = scheduler.get_donchian_signals()
    universe = scheduler.get_universe_tickers()
    total_universe = len(universe)

    formatted: dict[str, dict] = {}
    for ticker, cache in raw.items():
        buy_v = cache.get("buy_votes", 0)
        total_p = cache.get("total_periods", 9)
        trail = cache.get("trailing_stop")
        price = cache.get("price", 0)
        # 목표 비중: buy_votes / total_periods 비례 (최대 20%)
        target_weight = round(buy_v / total_p * 20, 1) if total_p else 0.0
        formatted[ticker] = {
            "signal":        cache.get("signal"),
            "summary":       f"{total_p}개 중 {buy_v}개 롱",
            "buy_votes":     buy_v,
            "sell_votes":    cache.get("sell_votes", 0),
            "total_periods": total_p,
            "trailing_stop": trail,
            "trailing_stop_pct": round((price - trail) / trail * 100, 2) if trail and trail > 0 else None,
            "target_weight_pct": target_weight,
            "price":         price,
            "reason":        cache.get("reason"),
            "ts":            cache.get("ts"),
        }
    return {
        "universe_count": total_universe,
        "signal_count":   len(formatted),
        "signals":        formatted,
    }


@app.get("/universe", tags=["Strategy"])
async def get_universe():
    """유니버스 목록 + 거래대금 근거 반환."""
    tickers = scheduler.get_universe_tickers()
    try:
        ticker_markets = await upbit.get_ticker_info(tickers)
    except Exception:
        ticker_markets = {}
    items = []
    for t in tickers:
        info = ticker_markets.get(t, {})
        items.append({
            "ticker":           t,
            "acc_trade_price_24h": info.get("acc_trade_price_24h"),
            "market":           info.get("market", t),
        })
    items.sort(key=lambda x: x["acc_trade_price_24h"] or 0, reverse=True)
    return {"count": len(items), "universe": items}


# ── 페이퍼 원장 ─────────────────────────────────────────────────

@app.get("/paper/balance", tags=["Paper"])
async def get_paper_balance_endpoint():
    """PAPER 모드 원장 잔고 — 초기자본·현재잔액·손익 (페이퍼 원장 기준)."""
    try:
        return await get_paper_balance()
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


# ── 거래 내역 ────────────────────────────────────────────────────

@app.get("/trades", tags=["Trades"])
async def get_trade_history(
    limit: int = Query(default=50, ge=1, le=500),
    symbol: str | None = Query(default=None),
):
    """최근 거래 내역 조회.

    Args:
        limit:  최대 반환 건수 (기본 50)
        symbol: 종목코드/티커 필터 (생략 시 전체)
    """
    try:
        trades = await get_trades(limit=limit, symbol=symbol)
        return {"count": len(trades), "trades": trades}
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


# ── 스케줄러 제어 ────────────────────────────────────────────────

@app.get("/scheduler/status", tags=["Scheduler"])
async def scheduler_status():
    """스케줄러 실행 상태 조회."""
    return {
        "running": scheduler._scheduler.running,
        "kis_symbols": scheduler._kis_symbols,
        "upbit_tickers": scheduler._upbit_tickers,
        "position_count": len(scheduler.get_positions()),
    }


@app.post("/scheduler/start", tags=["Scheduler"], dependencies=[Depends(require_admin)])
async def start_scheduler():
    """스케줄러 시작. 이미 실행 중이면 현재 상태 반환."""
    if scheduler._scheduler.running:
        return {"status": "already_running"}
    scheduler.start()
    return {"status": "started"}


@app.post("/scheduler/stop", tags=["Scheduler"], dependencies=[Depends(require_admin)])
async def stop_scheduler():
    """스케줄러 중지. 실행 중인 포지션은 유지됨 (주문 중단만)."""
    scheduler.stop()
    return {"status": "stopped"}


# ── 백테스트 ────────────────────────────────────────────────────

@app.post("/backtest", tags=["Backtest"])
async def backtest(body: BacktestRequest):
    """백테스트 실행.

    symbol(KIS) 또는 ticker(Upbit) 중 하나를 반드시 지정해야 한다.
    Backtrader는 CPU-bound이므로 별도 스레드에서 실행.
    """
    if not body.symbol and not body.ticker:
        raise HTTPException(status_code=400, detail="symbol(KIS) 또는 ticker(Upbit) 중 하나를 입력하세요.")
    if body.symbol and body.ticker:
        raise HTTPException(status_code=400, detail="symbol과 ticker를 동시에 지정할 수 없습니다.")

    try:
        if body.symbol:
            ohlcv = await kis.get_daily_ohlcv(body.symbol, count=body.count)
        else:
            ohlcv = await upbit.get_ohlcv(body.ticker, interval="days", count=min(body.count, 200))  # type: ignore[arg-type]

        result = await asyncio.to_thread(
            run_backtest,
            ohlcv,
            body.strategy,
            body.initial_cash,
            is_crypto=bool(body.ticker),
        )
        return asdict(result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


# ── KIS 종목 스크리닝 (Stage 8: 주식 보조 실험) ─────────────────

class ScanRequest(BaseModel):
    symbols: list[str] = Field(..., min_length=1, max_length=50)
    count: int = Field(default=200, ge=50, le=500)


@app.post("/scan/kis", tags=["Scan"])
async def scan_kis(body: ScanRequest):
    """KIS 종목 다중 Donchian 스크리닝.

    symbols 리스트를 일봉 Donchian 앙상블로 분석해 BUY/SELL/HOLD 신호 반환.
    감시 종목 추가 없이 신호만 조회할 때 사용.
    """
    from backend.strategies import donchian as donchian_strategy

    async def _analyze_one(symbol: str) -> dict:
        try:
            ohlcv = await kis.get_daily_ohlcv(symbol, count=body.count)
            if not ohlcv:
                return {"symbol": symbol, "signal": "NO_DATA", "reason": "일봉 데이터 없음"}
            price_data = await kis.get_price(symbol)
            current_price = float(price_data["current_price"])
            result = donchian_strategy.analyze(ohlcv, is_crypto=False)
            return {
                "symbol": symbol,
                "signal": result.signal,
                "reason": result.reason,
                "price": current_price,
                "metadata": result.metadata,
            }
        except Exception as exc:
            return {"symbol": symbol, "signal": "ERROR", "reason": str(exc)}

    results = await asyncio.gather(*[_analyze_one(s) for s in body.symbols])
    buy_list = [r for r in results if r["signal"] == "BUY"]
    return {
        "total": len(results),
        "buy_count": len(buy_list),
        "results": results,
    }


# ── 리포트 ──────────────────────────────────────────────────────

@app.post("/report/daily", tags=["Report"])
async def trigger_daily_report():
    """일일 백테스트 리포트 즉시 발송 (테스트·수동 트리거용)."""
    await send_daily_report()
    return {"status": "sent"}


# ── 포트폴리오 히스토리 ─────────────────────────────────────────

@app.get("/portfolio/history", tags=["Portfolio"])
async def get_portfolio_history(days: int = Query(default=30, ge=1, le=365)):
    """일별 포트폴리오 총평가액 히스토리 + 원금 대비 손익."""
    from backend.core.portfolio_snapshot import get_history, get_initial_capital
    history = await get_history(days)
    initial = await get_initial_capital()
    for row in history:
        if initial > 0:
            pnl_amt = row["total_value"] - initial
            pnl_pct = pnl_amt / initial * 100
            # NaN/inf 방어 (분모 0이나 비정상 값 차단)
            import math
            row["pnl_amount"] = pnl_amt if math.isfinite(pnl_amt) else 0.0
            row["pnl_pct"]    = pnl_pct if math.isfinite(pnl_pct) else 0.0
        else:
            row["pnl_amount"] = 0.0
            row["pnl_pct"]    = 0.0
    return {"initial_capital": initial, "history": history}


@app.post("/portfolio/snapshot", tags=["Portfolio"])
async def trigger_portfolio_snapshot():
    """포트폴리오 스냅샷 즉시 저장 (수동 트리거용)."""
    from backend.core.portfolio_snapshot import take_snapshot
    result = await take_snapshot()
    return result


# ── SSE 실시간 스트리밍 ──────────────────────────────────────────


@app.get("/stream", tags=["Stream"])
async def stream(request: Request):
    """SSE 스트림 — 5초마다 포지션 스냅샷 브로드캐스트.

    Event types:
        positions — 현재 포지션 전체 (entry_price, qty, stop/take 가격 등)
    """
    async def event_generator():
        while True:
            if await request.is_disconnected():
                break

            try:
                positions = scheduler.get_positions()
                yield {
                    "event": "positions",
                    "data": json.dumps(
                        {s: asdict(p) for s, p in positions.items()},
                        ensure_ascii=False,
                    ),
                }

                yield {
                    "event": "simlog",
                    "data": json.dumps(sim_log.get_logs(50), ensure_ascii=False),
                }

                yield {
                    "event": "signals",
                    "data": json.dumps(scheduler.get_donchian_signals(), ensure_ascii=False, default=_json_default),
                }
            except Exception:
                import logging as _log
                _log.getLogger(__name__).exception("[SSE] 이벤트 직렬화 오류")

            await asyncio.sleep(5)

    return EventSourceResponse(event_generator())
