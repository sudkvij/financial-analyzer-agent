import asyncio
from unittest import mock

import pytest

from financial_analyzer import agents, batch, pipeline
from financial_analyzer.validation import InvalidTickerError, normalize_ticker


def test_build_agents_plain(settings):
    built = agents.build_agents(settings)
    assert [a.name for a in built] == [
        "FundamentalAgent", "ProfitabilityAgent", "LiquidityAgent", "SupervisorAgent",
    ]
    assert built[3].can_handoff_to == []


def test_build_agents_with_evaluator(settings):
    built = agents.build_agents(settings.model_copy(update={"enable_evaluator": True}))
    assert built[-1].name == "EvaluatorAgent"
    assert built[3].can_handoff_to == ["EvaluatorAgent"]


async def test_invalid_ticker_rejected_before_workflow(settings):
    with mock.patch.object(pipeline, "_run_workflow") as run, pytest.raises(InvalidTickerError):
        await pipeline.run_analysis("not a ticker!", settings=settings)
    run.assert_not_called()


async def test_timeout(settings):
    async def hang(*_a, **_k):
        await asyncio.sleep(10)

    fast = settings.model_copy(update={"analysis_timeout_s": 0.1})
    with (
        mock.patch.object(pipeline, "_run_workflow", side_effect=hang),
        pytest.raises(pipeline.AnalysisTimeout),
    ):
        await pipeline.run_analysis("AAPL", settings=fast)


async def test_unexpected_error_is_wrapped(settings):
    with (
        mock.patch.object(pipeline, "_run_workflow", side_effect=KeyError("x")),
        pytest.raises(pipeline.AnalysisError, match="internal error"),
    ):
        await pipeline.run_analysis("AAPL", settings=settings)


async def test_batch_isolates_failures_and_bounds_concurrency(settings):
    active = {"now": 0, "max": 0}

    async def fake(ticker, settings=None, stream=False):
        t = normalize_ticker(ticker)
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.02)
        active["now"] -= 1
        if t == "BAD":
            raise pipeline.AnalysisError("No data for BAD.")
        return pipeline.AnalysisResult(ticker=t, report="r", elapsed_s=0.02)

    with mock.patch.object(batch, "run_analysis", side_effect=fake):
        results = await batch.parallel_portfolio_analysis(
            ["A", "B", "BAD", "C", "D", "1x"],
            settings=settings.model_copy(update={"max_concurrency": 2}),
        )

    assert [r["status"] for r in results] == [
        "success", "success", "failed", "success", "success", "failed",
    ]
    assert active["max"] == 2
