"""Shared fixtures. Tests are fully offline: no OpenAI or FMP calls."""

import os

# Set before the package is imported so get_settings() never needs real secrets.
# Explicit env vars also override anything in a developer's local .env.
os.environ.update(
    OPENAI_API_KEY="sk-test",
    FINANCIAL_MODELING_PREP_API_KEY="fmp-test",
    ENVIRONMENT="dev",
    API_KEYS="k1,k2",
    ENABLE_EVALUATOR="false",
    MAX_REVISIONS="1",
    MAX_CONCURRENCY="3",
    LOG_JSON="true",
)

import pandas as pd
import pytest

from financial_analyzer.config import get_settings
from financial_analyzer.pipeline import _initial_state
from financial_analyzer.thresholds import ALL_METRICS


class FakeStore:
    def __init__(self, state: dict):
        self.data = {"state": state}

    async def get(self, key, default=None):
        return self.data.get(key, default)

    async def set(self, key, value):
        self.data[key] = value


class FakeContext:
    """Minimal stand-in for llama_index Context (only ctx.store is used by tools)."""

    def __init__(self, ticker: str = "AAPL"):
        self.store = FakeStore(_initial_state(ticker))

    @property
    def state(self) -> dict:
        return self.store.data["state"]


@pytest.fixture
def settings():
    return get_settings()


@pytest.fixture
def ratios_frame() -> pd.DataFrame:
    """Shape of FinanceToolkit's collect_all_ratios() for one ticker."""
    return pd.DataFrame(
        {
            "2023": [0.20, 0.50, 0.25, 0.44, 1.1, 0.9, 1.5, 30.0],
            "2024": [0.25, 1.50, 0.24, 0.46, 0.9, 0.8, 1.8, float("nan")],
        },
        index=list(ALL_METRICS),
    )


@pytest.fixture
def ctx() -> FakeContext:
    return FakeContext()


GOOD_REPORT = (
    "Final health report for AAPL\n"
    + "\n".join(
        f"- {m}: 8/10 - most recent value {0.1 + i / 10:.2f} beats the threshold"
        for i, m in enumerate(ALL_METRICS)
    )
    + "\nOverall verdict: AAPL is financially healthy, with strong profitability "
    "and adequate liquidity."
)


@pytest.fixture
def good_report() -> str:
    return GOOD_REPORT
