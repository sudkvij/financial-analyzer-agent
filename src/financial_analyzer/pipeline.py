"""
pipeline.py
===========
Runs the multi-agent financial health workflow for one ticker.

Architecture: sequential pipeline with explicit handoffs (optionally with an
evaluator-optimizer loop when ENABLE_EVALUATOR=true).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass, field

from llama_index.core.agent.workflow import AgentStream, AgentWorkflow, ToolCallResult

from . import DISCLAIMER
from .agents import build_agents
from .config import Settings, get_settings
from .logging_setup import ticker_var
from .validation import normalize_ticker

log = logging.getLogger(__name__)


class AnalysisError(RuntimeError):
    """An analysis could not be completed. The message is safe to show to clients."""


class AnalysisTimeout(AnalysisError):
    pass


@dataclass
class AnalysisResult:
    ticker: str
    report: str
    elapsed_s: float
    evaluation: str | None = None
    evaluation_issues: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return asdict(self)


def _initial_state(ticker: str) -> dict:
    # JSON-safe values only, so the workflow context can be serialised.
    return {
        "ticker": ticker,
        "ratios": {},
        "profitability_ratios": {},
        "liquidity_ratios": {},
        "threshold_profitability_comments": None,
        "threshold_liquidity_comments": None,
        "overall_comments": None,
        "final_report": None,
        "revision_round": 0,
        "evaluation": None,
        "evaluation_feedback": None,
        "error": None,
    }


async def _run_workflow(ticker: str, settings: Settings, stream: bool) -> AnalysisResult:
    started = time.perf_counter()
    agents = build_agents(settings)
    workflow = AgentWorkflow(
        agents=agents,
        root_agent=agents[0].name,
        initial_state=_initial_state(ticker),
    )
    handler = workflow.run(
        user_msg=(
            f"Provide the fundamental analysis of {ticker} and "
            f"comments on the financial health of the company."
        ),
        max_iterations=settings.max_iterations,
    )

    try:
        last_agent = None
        async for event in handler.stream_events():
            if isinstance(event, ToolCallResult):
                log.debug("Tool call %s", event.tool_name)
                if stream:
                    print(f"\n[{event.tool_name}] -> {str(event.tool_output)[:90]}")
            elif isinstance(event, AgentStream) and event.delta:
                if event.current_agent_name != last_agent:
                    last_agent = event.current_agent_name
                    log.debug("Agent active: %s", last_agent)
                    if stream:
                        print(f"\n{'=' * 50}\n  Agent: {last_agent}\n{'=' * 50}")
                if stream:
                    print(event.delta, end="", flush=True)
        result = await handler
    except asyncio.CancelledError:
        # Timeout or shutdown: stop the workflow's background steps too.
        await _cancel_quietly(handler)
        raise

    state = await handler.ctx.store.get("state")
    if state.get("error"):
        raise AnalysisError(state["error"])

    if settings.enable_evaluator and state.get("final_report"):
        report = state["final_report"]
    else:
        report = str(result)

    return AnalysisResult(
        ticker=ticker,
        report=report,
        elapsed_s=round(time.perf_counter() - started, 2),
        evaluation=state.get("evaluation"),
        evaluation_issues=state.get("evaluation_issues") or [],
    )


async def _cancel_quietly(handler) -> None:
    try:
        await handler.cancel_run()
    except Exception:  # best effort during cancellation
        log.debug("cancel_run failed", exc_info=True)


async def run_analysis(
    ticker: str, *, settings: Settings | None = None, stream: bool = False
) -> AnalysisResult:
    """Run the full financial health analysis for one ticker.

    Raises InvalidTickerError for bad input, AnalysisTimeout if the run exceeds
    ANALYSIS_TIMEOUT_S, and AnalysisError for any other failure.
    """
    settings = settings or get_settings()
    ticker = normalize_ticker(ticker)
    token = ticker_var.set(ticker)
    try:
        log.info("Analysis started")
        result = await asyncio.wait_for(
            _run_workflow(ticker, settings, stream), timeout=settings.analysis_timeout_s
        )
        log.info("Analysis finished", extra={"elapsed_s": result.elapsed_s})
        return result
    except TimeoutError as exc:
        log.error("Analysis timed out", extra={"timeout_s": settings.analysis_timeout_s})
        raise AnalysisTimeout(
            f"Analysis of {ticker} timed out after {settings.analysis_timeout_s:.0f}s."
        ) from exc
    except AnalysisError as exc:
        log.warning("Analysis failed: %s", exc)
        raise
    except Exception as exc:
        log.exception("Analysis crashed")
        raise AnalysisError(f"Analysis of {ticker} failed due to an internal error.") from exc
    finally:
        ticker_var.reset(token)
