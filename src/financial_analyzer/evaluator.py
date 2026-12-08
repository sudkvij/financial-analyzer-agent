"""
evaluator.py
============
Evaluator-optimizer extension: an EvaluatorAgent reviews the report the
SupervisorAgent saved to shared state and sends it back for revision (at most
settings.max_revisions times) if it fails deterministic quality checks.

Enabled with ENABLE_EVALUATOR=true; wiring lives in agents.build_agents().
"""

# NOTE: no `from __future__ import annotations` here: LlamaIndex detects the
# `ctx: Context` parameter of tools by its real annotation, and string
# annotations silently stop the context from being injected.
import logging
import re

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.workflow import Context

from .config import get_settings
from .thresholds import ALL_METRICS

log = logging.getLogger(__name__)

_SCORE_RE = re.compile(r"\b(10|[1-9])\s*/\s*10\b")
_MIN_REPORT_CHARS = 300


def check_report(report: str | None, available_metrics: list[str]) -> list[str]:
    """Return a list of quality issues (empty list = approved)."""
    if not report or len(report.strip()) < _MIN_REPORT_CHARS:
        return ["The report is missing or too short. Save the full report with save_report."]

    issues: list[str] = []
    lower = report.lower()

    # Completeness: every metric with data must be discussed.
    missing = [m for m in available_metrics if m.lower() not in lower]
    if missing:
        issues.append(f"Metrics not covered: {', '.join(missing)}.")

    # Scoring: one 'N/10' score per available metric.
    scores = _SCORE_RE.findall(report)
    if len(scores) < len(available_metrics):
        issues.append(
            f"Found {len(scores)} scores in 'N/10' form; expected at least "
            f"{len(available_metrics)} (one per metric)."
        )

    # Justification: the report should quote actual figures.
    if len(re.findall(r"\d+\.\d+", report)) < len(available_metrics) // 2:
        issues.append("Scores are not backed by specific figures from the data.")

    # Verdict.
    if "verdict" not in lower and "overall" not in lower:
        issues.append("No overall verdict on the company's financial health.")

    return issues


async def evaluate_assessment(ctx: Context) -> str:
    """Review the saved health report for completeness, scoring and justification.

    Returns APPROVED, or REVISION NEEDED with the specific issues.
    """
    state = await ctx.store.get("state")
    available = [m for m in ALL_METRICS if (state.get("ratios") or {}).get(m)]
    issues = check_report(state.get("final_report"), available)
    rounds = state.get("revision_round", 0)
    max_revisions = get_settings().max_revisions

    if not issues:
        state["evaluation"] = "approved"
        await ctx.store.set("state", state)
        return "APPROVED. You are the last agent: reply with exactly 'APPROVED' and do not hand off."

    if rounds >= max_revisions:
        state["evaluation"] = "approved_with_issues"
        state["evaluation_issues"] = issues
        await ctx.store.set("state", state)
        log.warning("Report approved with unresolved issues", extra={"issues": issues})
        return (
            "APPROVED WITH ISSUES (revision limit reached). You are the last agent: "
            "reply with exactly 'APPROVED' and do not hand off."
        )

    feedback = "\n".join(f"- {i}" for i in issues)
    state["revision_round"] = rounds + 1
    state["evaluation_feedback"] = feedback
    await ctx.store.set("state", state)
    log.info("Requesting revision", extra={"round": rounds + 1, "issues": issues})
    return (
        "REVISION NEEDED. Hand off to the SupervisorAgent with this feedback:\n" + feedback
    )


def build_evaluator_agent(llm: FunctionCallingLLM) -> FunctionAgent:
    return FunctionAgent(
        name="EvaluatorAgent",
        description=(
            "Review the saved health report for completeness, consistency, "
            "and justification quality."
        ),
        system_prompt=(
            "You are a quality reviewer. Call evaluate_assessment exactly once.\n"
            "If it returns REVISION NEEDED, hand off to the SupervisorAgent, "
            "passing the feedback verbatim as the reason.\n"
            "If it returns APPROVED, you are the last agent: reply with exactly "
            "'APPROVED' and do not hand off.\n"
        ),
        llm=llm,
        tools=[evaluate_assessment],
        can_handoff_to=["SupervisorAgent"],
    )
