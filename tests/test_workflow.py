"""
End-to-end runs of the real AgentWorkflow with a scripted mock LLM.

These catch wiring bugs the unit tests can't: handoff permissions, tools
offered to each agent, and Context injection into tools (a string annotation
on `ctx` silently breaks it).
"""

from unittest import mock

import pytest
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import ToolSelection

from financial_analyzer import agents, pipeline, tools

_EXPECTED_OUTPUT_PREFIXES = (
    "Ratios extracted", "Profitability ratios for", "Liquidity ratios for", "All metrics for",
)


class ScriptedLLM:
    """Replays a fixed list of (content, tool_call) responses and checks tool results."""

    def __init__(self, script):
        self.queue = list(script)
        self.called: list[str] = []
        self.outputs: set[str] = set()
        self.llm = MockFunctionCallingLLM(response_generator=self._respond)

    def _respond(self, messages, **kwargs):
        offered = {t.metadata.name for t in kwargs.get("tools", [])}
        for m in messages:
            if m.role == "tool":
                text = str(m.content)
                assert "required positional argument" not in text, text
                assert "Encountered error" not in text, text
                if text.startswith(_EXPECTED_OUTPUT_PREFIXES):
                    self.outputs.add(text.split()[0])
        content, call = self.queue.pop(0)
        if call is None:
            return ChatMessage(role="assistant", content=content)
        name, args = call
        assert name in offered, f"{name} not offered to this agent; offered={sorted(offered)}"
        self.called.append(name)
        selection = ToolSelection(tool_id=f"call{len(self.called)}", tool_name=name, tool_kwargs=args)
        return ChatMessage(
            role="assistant", content=content, additional_kwargs={"tool_calls": [selection]}
        )


def handoff(to):
    return ("", ("handoff", {"to_agent": to, "reason": "done"}))


BASE_SCRIPT = [
    ("", ("get_fundamentals", {"ticker": "AAPL"})), handoff("ProfitabilityAgent"),
    ("", ("get_profitability_ratios", {})), handoff("LiquidityAgent"),
    ("", ("get_liquidity_ratios", {})), handoff("SupervisorAgent"),
    ("", ("get_overall_comments", {})),
]


async def _run(settings, script, ratios_frame, ticker="aapl"):
    scripted = ScriptedLLM(script)
    with mock.patch.object(agents, "build_llm", return_value=scripted.llm), \
         mock.patch.object(tools, "_fetch_ratios_sync", return_value=ratios_frame):
        result = await pipeline.run_analysis(ticker, settings=settings)
    assert not scripted.queue, f"unused script steps: {scripted.queue}"
    return result, scripted


async def test_plain_pipeline(settings, ratios_frame, good_report):
    result, scripted = await _run(settings, BASE_SCRIPT + [(good_report, None)], ratios_frame)
    assert result.ticker == "AAPL"
    assert result.report == good_report and result.evaluation is None
    assert scripted.outputs == {"Ratios", "Profitability", "Liquidity", "All"}


async def test_evaluator_revision_loop(settings, ratios_frame, good_report):
    script = BASE_SCRIPT + [
        ("", ("save_report", {"report": "Overall comments done."})), handoff("EvaluatorAgent"),
        ("", ("evaluate_assessment", {})), handoff("SupervisorAgent"),
        ("", ("save_report", {"report": good_report})), handoff("EvaluatorAgent"),
        ("", ("evaluate_assessment", {})), ("APPROVED", None),
    ]
    result, scripted = await _run(
        settings.model_copy(update={"enable_evaluator": True}), script, ratios_frame
    )
    assert result.report == good_report
    assert result.evaluation == "approved"
    assert scripted.called.count("evaluate_assessment") == 2


async def test_data_error_raises_analysis_error(settings):
    scripted = ScriptedLLM([("", ("get_fundamentals", {"ticker": "ZZZZ"})), ("No data.", None)])
    err = tools.TickerDataNotFound("No financial ratios returned for ZZZZ.")
    with (
        mock.patch.object(agents, "build_llm", return_value=scripted.llm),
        mock.patch.object(tools, "_fetch_ratios_sync", side_effect=err),
        pytest.raises(pipeline.AnalysisError, match="ZZZZ"),
    ):
        await pipeline.run_analysis("ZZZZ", settings=settings)
