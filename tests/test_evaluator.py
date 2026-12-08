from financial_analyzer import evaluator
from financial_analyzer.thresholds import ALL_METRICS

METRICS = list(ALL_METRICS)


def test_good_report_passes(good_report):
    assert evaluator.check_report(good_report, METRICS) == []


def test_placeholder_report_fails():
    assert evaluator.check_report("Overall comments done.", METRICS)


def test_missing_metric_and_scores_are_reported(good_report):
    report = good_report.replace("Quick Ratio: 8/10", "")
    issues = evaluator.check_report(report, METRICS)
    assert any("Quick Ratio" in i for i in issues)
    assert any("scores" in i for i in issues)


def test_only_available_metrics_are_required(good_report):
    report = good_report.replace("Quick Ratio", "QR")
    available = [m for m in METRICS if m != "Quick Ratio"]
    assert evaluator.check_report(report, available) == []


async def test_revision_then_approve_with_issues(ctx, ratios_frame):
    ctx.state["ratios"] = {m: {"2024": 1.0} for m in METRICS}
    ctx.state["final_report"] = "too short"

    first = await evaluator.evaluate_assessment(ctx)
    assert first.startswith("REVISION NEEDED")
    assert ctx.state["revision_round"] == 1 and ctx.state["evaluation_feedback"]

    second = await evaluator.evaluate_assessment(ctx)
    assert second.startswith("APPROVED WITH ISSUES")
    assert ctx.state["evaluation"] == "approved_with_issues"


async def test_good_report_is_approved(ctx, good_report):
    ctx.state["ratios"] = {m: {"2024": 1.0} for m in METRICS}
    ctx.state["final_report"] = good_report
    out = await evaluator.evaluate_assessment(ctx)
    assert out.startswith("APPROVED.") and ctx.state["evaluation"] == "approved"
