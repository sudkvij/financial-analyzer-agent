"""
tools.py
========
Tool functions for the multi-agent financial health analyzer.

Each agent has a dedicated tool that reads from and writes to the shared
workflow state (ctx.store "state"). Tools never raise into the agent loop:
on failure they record state["error"] and return an "ERROR: ..." string so
the agent can stop cleanly and the pipeline can report the failure.

Tool outputs include the actual metric values and thresholds: the workflow
only injects state into the prompt at the start of a run, so tool output is
the only way later agents see the data they are asked to score.
"""

# NOTE: no `from __future__ import annotations` here: LlamaIndex detects the
# `ctx: Context` parameter of tools by its real annotation, and string
# annotations silently stop the context from being injected.
import asyncio
import logging
import math
from typing import Any

import pandas as pd
from llama_index.core.workflow import Context
from tenacity import (
    AsyncRetrying,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import get_settings
from .thresholds import (
    ALL_METRICS,
    LIQUIDITY_THRESHOLDS,
    PROFITABILITY_THRESHOLDS,
    format_threshold_prompt,
)
from .validation import InvalidTickerError, normalize_ticker

log = logging.getLogger(__name__)

# How many of the most recent periods to show the LLM per metric.
_PERIODS_SHOWN = 3


class TickerDataNotFound(Exception):
    """The data provider returned nothing usable for this ticker (not retried)."""


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def _fetch_ratios_sync(ticker: str, api_key: str, start_date: str) -> pd.DataFrame:
    """Blocking call to Financial Modeling Prep via FinanceToolkit."""
    # Imported lazily: financetoolkit is heavy and only needed at call time.
    from financetoolkit import Toolkit

    toolkit = Toolkit(
        [ticker], api_key=api_key, start_date=start_date, progress_bar=False
    )
    ratios = toolkit.ratios.collect_all_ratios()

    if ratios is None or ratios.empty:
        raise TickerDataNotFound(f"No financial ratios returned for {ticker}.")
    # Multi-ticker results are indexed (ticker, ratio); normalise to ratio only.
    if isinstance(ratios.index, pd.MultiIndex):
        if ticker not in ratios.index.get_level_values(0):
            raise TickerDataNotFound(f"No financial ratios returned for {ticker}.")
        ratios = ratios.xs(ticker, level=0)
    return ratios


def _to_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _extract_metrics(ratios: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Keep only the metrics we score, as JSON-safe {metric: {period: value}}."""
    metrics: dict[str, dict[str, float | None]] = {}
    for name in ALL_METRICS:
        if name in ratios.index:
            row = ratios.loc[name]
            if isinstance(row, pd.DataFrame):  # duplicate index labels
                row = row.iloc[0]
            metrics[name] = {str(period): _to_float(v) for period, v in row.items()}
    return metrics


async def fetch_metrics(ticker: str) -> dict[str, dict[str, float | None]]:
    """Fetch scored metrics for a ticker, off the event loop, with retries."""
    settings = get_settings()
    retrying = AsyncRetrying(
        stop=stop_after_attempt(settings.fmp_max_attempts),
        wait=wait_exponential(multiplier=1, max=10),
        retry=retry_if_not_exception_type(TickerDataNotFound),
        reraise=True,
    )
    async for attempt in retrying:
        with attempt:
            if attempt.retry_state.attempt_number > 1:
                log.warning("Retrying FMP fetch", extra={"attempt": attempt.retry_state.attempt_number})
            ratios = await asyncio.to_thread(
                _fetch_ratios_sync,
                ticker,
                settings.financial_modeling_prep_api_key.get_secret_value(),
                settings.ratios_start_date,
            )
    metrics = _extract_metrics(ratios)
    if not metrics:
        raise TickerDataNotFound(f"None of the scored metrics are available for {ticker}.")
    return metrics


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _format_value(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_metrics(metrics: dict[str, dict[str, float | None]], names: list[str]) -> str:
    lines = []
    for name in names:
        series = metrics.get(name)
        if not series:
            lines.append(f"- {name}: NOT AVAILABLE (do not score; say data is missing)")
            continue
        recent = list(series.items())[-_PERIODS_SHOWN:]
        values = ", ".join(f"{period}: {_format_value(v)}" for period, v in recent)
        lines.append(f"- {name}: {values}")
    return "\n".join(lines)


async def _fail(ctx: Context, state: dict, message: str) -> str:
    state["error"] = message
    await ctx.store.set("state", state)
    log.error("Tool failure: %s", message)
    return (
        f"ERROR: {message} Do not retry and do not hand off. "
        "Reply with a short explanation of the error."
    )


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------


async def get_fundamentals(ctx: Context, ticker: str) -> str:
    """Collect all fundamental ratios for a given ticker.

    Used by: FundamentalAgent (root agent in the pipeline).
    Writes to shared state: ticker, ratios.
    """
    state = await ctx.store.get("state")
    if state.get("ratios"):
        return f"Ratios already extracted for {state['ticker']}. Hand off now."

    # The pipeline pins the validated ticker in state; ignore anything else
    # the LLM might pass so a run can only ever analyse the requested company.
    try:
        ticker = state.get("ticker") or normalize_ticker(ticker)
    except InvalidTickerError as exc:
        return await _fail(ctx, state, str(exc))

    try:
        metrics = await fetch_metrics(ticker)
    except TickerDataNotFound as exc:
        return await _fail(ctx, state, str(exc))
    except Exception as exc:  # network / provider errors after retries
        log.exception("FMP fetch failed")
        return await _fail(ctx, state, f"Could not fetch data for {ticker}: {type(exc).__name__}.")

    state["ticker"] = ticker
    state["ratios"] = metrics
    await ctx.store.set("state", state)
    log.info("Ratios extracted", extra={"metrics_found": len(metrics)})
    return f"Ratios extracted for {ticker} ({len(metrics)}/{len(ALL_METRICS)} metrics available)."


async def _score_category(
    ctx: Context, thresholds: dict, category: str, ratios_key: str, comments_key: str
) -> str:
    state = await ctx.store.get("state")
    if state.get("error"):
        return f"ERROR: {state['error']} Do not hand off."
    if not state.get("ratios"):
        return "No ratios found. The FundamentalAgent must run get_fundamentals first."

    names = list(thresholds)
    metrics = state["ratios"]
    state[ratios_key] = {n: metrics[n] for n in names if n in metrics}
    threshold_prompt = format_threshold_prompt(thresholds, category)
    state[comments_key] = threshold_prompt
    await ctx.store.set("state", state)

    log.info("%s ratios prepared", category, extra={"available": len(state[ratios_key])})
    return (
        f"{category} ratios for {state['ticker']} (most recent periods last):\n"
        f"{_format_metrics(metrics, names)}\n\n"
        f"{threshold_prompt}\n"
        "Score each available metric 1-10 using the most recent period, "
        "written as 'N/10', with a one-line data-backed justification."
    )


async def get_profitability_ratios(ctx: Context) -> str:
    """Return profitability ratios and their thresholds for scoring.

    Used by: ProfitabilityAgent.
    Writes to shared state: profitability_ratios, threshold_profitability_comments.
    """
    return await _score_category(
        ctx, PROFITABILITY_THRESHOLDS, "Profitability",
        "profitability_ratios", "threshold_profitability_comments",
    )


async def get_liquidity_ratios(ctx: Context) -> str:
    """Return liquidity ratios and their thresholds for scoring.

    Used by: LiquidityAgent.
    Writes to shared state: liquidity_ratios, threshold_liquidity_comments.
    """
    return await _score_category(
        ctx, LIQUIDITY_THRESHOLDS, "Liquidity",
        "liquidity_ratios", "threshold_liquidity_comments",
    )


async def get_overall_comments(ctx: Context) -> str:
    """Return all scored metrics so the supervisor can write the final report.

    Used by: SupervisorAgent (final agent in the pipeline).
    Writes to shared state: overall_comments.
    """
    state = await ctx.store.get("state")
    if state.get("error"):
        return f"ERROR: {state['error']} Do not hand off."
    if state.get("threshold_profitability_comments") is None:
        return "No profitability comments found."
    if state.get("threshold_liquidity_comments") is None:
        return "No liquidity comments found."

    state["overall_comments"] = "ready"
    feedback = state.get("evaluation_feedback")
    await ctx.store.set("state", state)

    summary = (
        f"All metrics for {state['ticker']} (most recent periods last):\n"
        f"{_format_metrics(state['ratios'], list(ALL_METRICS))}\n"
        "Use the scores the ProfitabilityAgent and LiquidityAgent gave above."
    )
    if feedback:
        summary += f"\n\nREVIEWER FEEDBACK TO ADDRESS:\n{feedback}"
    return summary


async def save_report(ctx: Context, report: str) -> str:
    """Save the complete final health report (full text) for quality review.

    Used by: SupervisorAgent when the evaluator is enabled.
    Writes to shared state: final_report.
    """
    state = await ctx.store.get("state")
    state["final_report"] = report
    await ctx.store.set("state", state)
    return "Report saved. Hand off to the EvaluatorAgent now."
