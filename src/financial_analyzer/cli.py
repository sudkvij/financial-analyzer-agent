"""
Command-line entry point.

    financial-analyzer analyze AAPL            # stream one analysis
    financial-analyzer batch AAPL MSFT JPM     # parallel batch, JSON output
    python -m financial_analyzer analyze AAPL  # same, without installing
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .batch import parallel_portfolio_analysis
from .config import get_settings
from .logging_setup import configure_logging
from .pipeline import AnalysisError, run_analysis
from .validation import InvalidTickerError

DEFAULT_PORTFOLIO = ["AAPL", "MSFT", "GOOGL", "NVDA", "JPM"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="financial-analyzer")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("analyze", help="Analyse a single ticker")
    one.add_argument("ticker")
    many = sub.add_parser("batch", help="Analyse several tickers in parallel")
    many.add_argument("tickers", nargs="*", default=DEFAULT_PORTFOLIO)
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, json_output=settings.log_json)

    if args.command == "analyze":
        try:
            result = asyncio.run(run_analysis(args.ticker, stream=True))
        except (InvalidTickerError, AnalysisError) as exc:
            print(f"\nERROR: {exc}", file=sys.stderr)
            return 1
        print(f"\n\n{'=' * 50}\nFINAL RESULT ({result.elapsed_s}s)\n{'=' * 50}")
        print(result.report)
        print(f"\n{result.disclaimer}")
        return 0

    results = asyncio.run(parallel_portfolio_analysis(args.tickers))
    print(json.dumps(results, indent=2))
    return 0 if all(r["status"] == "success" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
