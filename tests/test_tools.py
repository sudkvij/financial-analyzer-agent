import asyncio
import time
from unittest import mock

import pytest
from conftest import FakeContext

from financial_analyzer import tools


@pytest.fixture
def fetch(ratios_frame):
    with mock.patch.object(tools, "_fetch_ratios_sync", return_value=ratios_frame) as m:
        yield m


@pytest.fixture
def no_backoff():
    with mock.patch("asyncio.sleep", new=mock.AsyncMock()):
        yield


async def test_fundamentals_uses_pinned_ticker_not_llm_argument(ctx, fetch):
    out = await tools.get_fundamentals(ctx, "MSFT")
    assert fetch.call_args.args[0] == "AAPL"
    assert "8/8 metrics" in out
    assert set(ctx.state["ratios"]) == set(tools.ALL_METRICS)


async def test_fundamentals_is_called_once(ctx, fetch):
    await tools.get_fundamentals(ctx, "AAPL")
    out = await tools.get_fundamentals(ctx, "AAPL")
    assert "already" in out and fetch.call_count == 1


async def test_category_tools_return_values_and_thresholds(ctx, fetch):
    await tools.get_fundamentals(ctx, "AAPL")
    prof = await tools.get_profitability_ratios(ctx)
    assert "Return on Assets: 2023: 0.2000, 2024: 0.2500" in prof
    assert "Profitability Thresholds" in prof
    liq = await tools.get_liquidity_ratios(ctx)
    assert "Interest Coverage Ratio: 2023: 30.0000, 2024: n/a" in liq
    overall = await tools.get_overall_comments(ctx)
    assert "Gross Margin" in overall and "Quick Ratio" in overall


async def test_category_tool_before_fundamentals(ctx):
    out = await tools.get_profitability_ratios(ctx)
    assert "get_fundamentals first" in out


async def test_unknown_ticker_is_not_retried(no_backoff):
    ctx = FakeContext("ZZZZ")
    err = tools.TickerDataNotFound("No financial ratios returned for ZZZZ.")
    with mock.patch.object(tools, "_fetch_ratios_sync", side_effect=err) as m:
        out = await tools.get_fundamentals(ctx, "ZZZZ")
    assert out.startswith("ERROR") and m.call_count == 1
    assert "ZZZZ" in ctx.state["error"]


async def test_transient_errors_are_retried(ctx, ratios_frame, no_backoff):
    with mock.patch.object(
        tools, "_fetch_ratios_sync", side_effect=[ConnectionError("boom"), ratios_frame]
    ) as m:
        out = await tools.get_fundamentals(ctx, "AAPL")
    assert m.call_count == 2 and "8/8" in out


async def test_persistent_errors_become_error_message(ctx, no_backoff):
    with mock.patch.object(tools, "_fetch_ratios_sync", side_effect=ConnectionError("down")):
        out = await tools.get_fundamentals(ctx, "AAPL")
    assert out.startswith("ERROR") and "ConnectionError" in ctx.state["error"]


async def test_fetch_does_not_block_event_loop(ratios_frame):
    def slow(*_):
        time.sleep(0.4)
        return ratios_frame

    with mock.patch.object(tools, "_fetch_ratios_sync", side_effect=slow):
        started = time.perf_counter()
        await asyncio.gather(
            *(tools.get_fundamentals(FakeContext(t), t) for t in ["A", "B", "C", "D"])
        )
    assert time.perf_counter() - started < 1.0


async def test_save_report(ctx):
    await tools.save_report(ctx, "the report")
    assert ctx.state["final_report"] == "the report"
