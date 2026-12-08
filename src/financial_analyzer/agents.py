"""
agents.py
=========
Agent definitions for the multi-agent financial health analyzer.

Architecture: sequential pipeline with explicit handoffs
    FundamentalAgent -> ProfitabilityAgent -> LiquidityAgent -> SupervisorAgent
optionally followed by an EvaluatorAgent (evaluator-optimizer loop).

Agents are built per run by build_agents() rather than at import time, so
configuration and secrets are read when the run starts, not when the module
is imported, and concurrent runs share no agent objects.

Two disciplines keep runs deterministic: every prompt tells its agent to call
its tool exactly once before handing off, and the terminal agent writes the
final answer itself instead of handing off.
"""

from __future__ import annotations

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

from .config import Settings
from .evaluator import build_evaluator_agent
from .tools import (
    get_fundamentals,
    get_liquidity_ratios,
    get_overall_comments,
    get_profitability_ratios,
    save_report,
)

_ON_ERROR = (
    "If a tool returns a message starting with 'ERROR:', do not retry and do not "
    "hand off: reply with a one-sentence explanation of the error.\n"
)


def build_llm(settings: Settings) -> OpenAI:
    return OpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


def build_agents(settings: Settings) -> list[FunctionAgent]:
    """Build the agent list for one workflow run. The first agent is the root."""
    llm = build_llm(settings)
    use_evaluator = settings.enable_evaluator

    fundamental_agent = FunctionAgent(
        name="FundamentalAgent",
        description="Collect fundamental ratios for a given ticker.",
        system_prompt=(
            "You are the fundamental analyst that extracts fundamental ratios "
            "for a given ticker.\n"
            "Call get_fundamentals exactly once for the requested ticker; "
            "never call it a second time.\n"
            "Once the ratios are extracted, hand off control to the "
            "ProfitabilityAgent.\n" + _ON_ERROR
        ),
        llm=llm,
        tools=[get_fundamentals],
        can_handoff_to=["ProfitabilityAgent"],
    )

    profitability_agent = FunctionAgent(
        name="ProfitabilityAgent",
        description=(
            "Score profitability ratios (ROA, ROE, Net Profit Margin, Gross Margin) "
            "from 1 to 10 against threshold values."
        ),
        system_prompt=(
            "You are the ProfitabilityAgent.\n"
            "Call get_profitability_ratios exactly once. It returns the ratio "
            "values and the thresholds.\n"
            "Score each available ratio from 1 to 10 against the thresholds, "
            "written as 'N/10', with a one-line justification that quotes the "
            "most recent value. DO NOT ADD anything else.\n"
            "Then hand off control to the LiquidityAgent.\n" + _ON_ERROR
        ),
        llm=llm,
        tools=[get_profitability_ratios],
        can_handoff_to=["LiquidityAgent"],
    )

    liquidity_agent = FunctionAgent(
        name="LiquidityAgent",
        description=(
            "Score liquidity ratios (Current Ratio, Quick Ratio, Debt-to-Equity, "
            "Interest Coverage) from 1 to 10 against threshold values."
        ),
        system_prompt=(
            "You are the LiquidityAgent.\n"
            "Call get_liquidity_ratios exactly once. It returns the ratio values "
            "and the thresholds.\n"
            "Score each available ratio from 1 to 10 against the thresholds, "
            "written as 'N/10', with a one-line justification that quotes the "
            "most recent value. DO NOT ADD anything else.\n"
            "Then hand off control to the SupervisorAgent.\n" + _ON_ERROR
        ),
        llm=llm,
        tools=[get_liquidity_ratios],
        can_handoff_to=["SupervisorAgent"],
    )

    report_spec = (
        "The final health report must list every profitability and liquidity "
        "metric with its 'N/10' score and a one-line justification quoting the "
        "figure, then give an overall verdict on the company, justified with data.\n"
    )
    if use_evaluator:
        supervisor_prompt = (
            "You are a fundamental analyst and supervisor. You collect comments "
            "from the ProfitabilityAgent and LiquidityAgent.\n"
            "Call get_overall_comments once, then write the final health report.\n"
            + report_spec
            + "Call save_report with the COMPLETE report text, then hand off to "
            "the EvaluatorAgent.\n"
            "If you are handed back reviewer feedback, revise the report to fix "
            "every point, call save_report again with the full revised report, "
            "and hand off to the EvaluatorAgent again.\n" + _ON_ERROR
        )
        supervisor_tools = [get_overall_comments, save_report]
        supervisor_handoffs = ["EvaluatorAgent"]
    else:
        supervisor_prompt = (
            "You are a fundamental analyst and supervisor. You collect comments "
            "from the ProfitabilityAgent and LiquidityAgent.\n"
            "Call get_overall_comments exactly once, then write the final health "
            "report yourself.\n"
            + report_spec
            + "You are the last agent in the pipeline: write the final answer "
            "yourself and do not hand off.\n" + _ON_ERROR
        )
        supervisor_tools = [get_overall_comments]
        # An empty list makes this agent terminal. Omitting the argument
        # would mean "can hand off to ANY agent" in AgentWorkflow.
        supervisor_handoffs = []

    supervisor_agent = FunctionAgent(
        name="SupervisorAgent",
        description=(
            "Write the final report on the overall health of the firm from the "
            "other agents' scores."
        ),
        system_prompt=supervisor_prompt,
        llm=llm,
        tools=supervisor_tools,
        can_handoff_to=supervisor_handoffs,
    )

    agents = [fundamental_agent, profitability_agent, liquidity_agent, supervisor_agent]
    if use_evaluator:
        agents.append(build_evaluator_agent(llm))
    return agents
