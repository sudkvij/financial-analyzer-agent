"""Input validation. Tickers are checked before they reach any prompt or API."""

from __future__ import annotations

import re

# 1-10 chars: letters/digits plus '.' or '-' (e.g. BRK.B, RDS-A). Must start with a letter.
_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


class InvalidTickerError(ValueError):
    pass


def normalize_ticker(raw: str) -> str:
    """Return an upper-cased, validated ticker or raise InvalidTickerError."""
    if not isinstance(raw, str):
        raise InvalidTickerError("Ticker must be a string.")
    ticker = raw.strip().upper()
    if not _TICKER_RE.fullmatch(ticker):
        raise InvalidTickerError(
            f"Invalid ticker {raw[:20]!r}: expected 1-10 characters "
            "(letters, digits, '.' or '-'), starting with a letter."
        )
    return ticker
