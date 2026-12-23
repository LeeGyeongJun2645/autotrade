"""PAPER 모드 원장.

초기 자본 1,000,000원 입금으로 시작.
매수/매도 시 원장 갱신, 잔액·손익 조회 지원.
LIVE 모드에서는 호출하지 않는다.
"""

import logging

import aiosqlite

from backend.db.database import DB_PATH

logger = logging.getLogger(__name__)

_INITIAL_CAPITAL = 1_000_000.0  # 페이퍼 초기 자본


async def init_paper_ledger() -> None:
    """paper_ledger 테이블 생성 + 초기 입금 1,000,000원 (최초 1회)."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA busy_timeout=5000")
        await db.execute("""
            CREATE TABLE IF NOT EXISTS paper_ledger (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime')),
                type       TEXT    NOT NULL,
                symbol     TEXT,
                amount     REAL    NOT NULL,
                balance    REAL    NOT NULL,
                note       TEXT
            )
        """)
        cur = await db.execute("SELECT COUNT(*) FROM paper_ledger WHERE type='DEPOSIT'")
        count = (await cur.fetchone())[0]
        if count == 0:
            await db.execute(
                "INSERT INTO paper_ledger (type, amount, balance, note) VALUES ('DEPOSIT', ?, ?, ?)",
                (_INITIAL_CAPITAL, _INITIAL_CAPITAL, "페이퍼 초기 입금"),
            )
            logger.info("[PaperLedger] 초기 입금 %.0f원 완료", _INITIAL_CAPITAL)
        await db.commit()


async def get_paper_balance() -> dict:
    """현재 잔액·손익 반환.

    Returns:
        {
            "initial":  1000000.0,
            "balance":  float,       # 현재 잔액
            "pnl":      float,       # 손익 (원화)
            "pnl_pct":  float,       # 손익률 (%)
            "records":  int,         # 거래 건수
        }
    """
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA busy_timeout=5000")
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT balance, COUNT(*) as cnt FROM paper_ledger ORDER BY id DESC LIMIT 1"
        )
        row = await cur.fetchone()
        if row is None:
            return {"initial": _INITIAL_CAPITAL, "balance": _INITIAL_CAPITAL, "pnl": 0.0, "pnl_pct": 0.0, "records": 0}
        balance = float(row["balance"])
        cnt_cur = await db.execute("SELECT COUNT(*) FROM paper_ledger WHERE type != 'DEPOSIT'")
        cnt_row = await cnt_cur.fetchone()
        records = cnt_row[0] if cnt_row else 0
    pnl = balance - _INITIAL_CAPITAL
    pnl_pct = pnl / _INITIAL_CAPITAL * 100
    return {
        "initial": _INITIAL_CAPITAL,
        "balance": balance,
        "pnl": round(pnl, 2),
        "pnl_pct": round(pnl_pct, 4),
        "records": records,
    }


async def record_buy(symbol: str, amount_krw: float) -> float:
    """매수 기록 — 잔액에서 amount_krw 차감. 잔액 반환."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA busy_timeout=5000")
        cur = await db.execute("SELECT balance FROM paper_ledger ORDER BY id DESC LIMIT 1")
        row = await cur.fetchone()
        prev = float(row[0]) if row else _INITIAL_CAPITAL
        new_balance = prev - amount_krw
        await db.execute(
            "INSERT INTO paper_ledger (type, symbol, amount, balance, note) VALUES ('BUY', ?, ?, ?, ?)",
            (symbol, -amount_krw, new_balance, f"매수 {symbol}"),
        )
        await db.commit()
    return new_balance


async def record_sell(symbol: str, proceeds_krw: float, profit_rate: float) -> float:
    """매도 기록 — 잔액에 proceeds_krw 추가. 잔액 반환."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA busy_timeout=5000")
        cur = await db.execute("SELECT balance FROM paper_ledger ORDER BY id DESC LIMIT 1")
        row = await cur.fetchone()
        prev = float(row[0]) if row else _INITIAL_CAPITAL
        new_balance = prev + proceeds_krw
        pct = round(profit_rate * 100, 2)
        await db.execute(
            "INSERT INTO paper_ledger (type, symbol, amount, balance, note) VALUES ('SELL', ?, ?, ?, ?)",
            (symbol, proceeds_krw, new_balance, f"매도 {symbol} {'+' if pct>=0 else ''}{pct}%"),
        )
        await db.commit()
    return new_balance
