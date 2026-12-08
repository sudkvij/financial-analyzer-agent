"""
batch.py
========
Parallel multi-company analysis: one independent pipeline per ticker, run
concurrently with asyncio but capped at MAX_CONCURRENCY so the OpenAI and FMP
rate limits are respected. One failing ticker never fails the batch.
"""

from __future__ import annotations

import asyncio
import logging
import time

from .config import Settings, get_settings
from .pipeline import AnalysisError, run_analysis
from .validation import InvalidTickerError

log = logging.getLogger(__name__)


async def _analyze_one(ticker: str, settings: Settings, sem: asyncio.Semaphore) -> dict:
    async with sem:
        try:
            result = await run_analysis(ticker, settings=settings)
            return {"ticker": result.ticker, "status": "success", **result.to_dict()}
        except (InvalidTickerError, AnalysisError) as exc:
            return {"ticker": ticker, "status": "failed", "error": str(exc)}


async def parallel_portfolio_analysis(
    tickers: list[str], *, settings: Settings | None = None
) -> list[dict]:
    """Analyse several companies concurrently (bounded by MAX_CONCURRENCY)."""
    settings = settings or get_settings()
    sem = asyncio.Semaphore(settings.max_concurrency)
    started = time.perf_counter()

    results = await asyncio.gather(*(_analyze_one(t, settings, sem) for t in tickers))

    elapsed = time.perf_counter() - started
    ok = sum(r["status"] == "success" for r in results)
    log.info(
        "Batch complete",
        extra={
            "tickers": len(tickers),
            "succeeded": ok,
            "failed": len(tickers) - ok,
            "elapsed_s": round(elapsed, 1),
            "max_concurrency": settings.max_concurrency,
        },
    )
    return results


async def sequential_portfolio_analysis(
    tickers: list[str], *, settings: Settings | None = None
) -> list[dict]:
    """Analyse companies one at a time (baseline for comparing with parallel)."""
    settings = settings or get_settings()
    sem = asyncio.Semaphore(1)
    return [await _analyze_one(t, settings, sem) for t in tickers]
