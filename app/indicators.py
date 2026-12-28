"""
Indicator definitions: everything shown on the dashboard is derived here
from the raw sources (app/sources.py), and every alt season condition and
threshold is defined once, in CONDITIONS.

Methodology (see README "Indicator logic"):
- "Crypto market" means CoinGecko's total market cap minus stablecoins and
  tokenized real-world assets (gold, treasuries, funds, loans). Those hold
  ~16% of the total and are not altcoins; counting them made Bitcoin
  dominance look ~10 points lower than it is.
- Performance vs BTC is computed from USD changes as (1 + alt) / (1 + btc) - 1.
- RSI is the standard 14-day RSI with Wilder's smoothing on daily closes.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Callable

# --- pure calculations -------------------------------------------------------


def wilder_rsi(closes: list[float], period: int = 14) -> float | None:
    """Standard RSI (Wilder's smoothing, as on TradingView). Needs period + 1 closes."""
    if len(closes) <= period or any(c <= 0 for c in closes):
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    return round(100 - 100 / (1 + avg_gain / avg_loss), 2)


def price_change_over(prices: list[tuple[int, float]], days: int) -> float | None:
    """Percent change from the point nearest `days` before the last one."""
    if len(prices) < 2:
        return None
    last_ts, last_price = prices[-1]
    target = last_ts - days * 86_400_000
    start_ts, start_price = min(prices, key=lambda p: abs(p[0] - target))
    if start_price <= 0 or abs(start_ts - target) > 2 * 86_400_000:
        return None
    return (last_price / start_price - 1) * 100


def relative_change(asset_pct: float, base_pct: float) -> float:
    """Percent change of an asset measured in units of the base asset."""
    return ((1 + asset_pct / 100) / (1 + base_pct / 100) - 1) * 100


# --- derived indicators ------------------------------------------------------

BREADTH_COINS = 50     # top altcoins checked against BTC
MIN_BREADTH_COINS = 40  # fewer with 30-day data and the breadth is not reported


def derive(data: dict) -> dict:
    """All dashboard values from the raw sources. Missing inputs give None."""
    out: dict = {key: None for key in (
        "btc_dominance", "btc_dominance_standard", "altcoin_market_cap", "altcoin_dominance",
        "pegged_share", "eth_btc", "alt_breadth", "alt_breadth_count", "top10_median_vs_btc",
        "alt_performance", "alt_volume_share", "btc_rsi", "btc_roi_30d", "fear_greed", "fear_greed_label",
    )}
    glob, pegged, coins = data.get("global"), data.get("pegged"), data.get("top_coins")
    pegged_ids = set(pegged["ids"]) if pegged else None

    if glob:
        total = glob["total_market_cap_usd"]
        btc_cap = total * glob["btc_dominance_pct"] / 100
        out["btc_dominance_standard"] = glob["btc_dominance_pct"]
        if pegged and total > pegged["market_cap_usd"] > 0:
            crypto = total - pegged["market_cap_usd"]
            out["btc_dominance"] = btc_cap / crypto * 100
            out["altcoin_market_cap"] = crypto - btc_cap
            out["altcoin_dominance"] = 100 - out["btc_dominance"]
            out["pegged_share"] = pegged["market_cap_usd"] / total * 100

    out["eth_btc"] = data.get("eth_btc")

    if coins and pegged_ids is not None:
        btc = next((c for c in coins if c["id"] == "bitcoin"), None)
        alts = [c for c in coins if c["id"] != "bitcoin" and c["id"] not in pegged_ids]
        if btc and btc.get("change_30d") is not None:
            top = [
                {"symbol": c["symbol"], "name": c["name"], "change_30d": c["change_30d"],
                 "vs_btc": relative_change(c["change_30d"], btc["change_30d"])}
                for c in alts[:BREADTH_COINS] if c.get("change_30d") is not None
            ]
            if len(top) >= MIN_BREADTH_COINS:
                out["alt_breadth"] = sum(1 for c in top if c["vs_btc"] > 0) / len(top) * 100
                out["alt_breadth_count"] = len(top)
                out["alt_performance"] = top
            top10 = [relative_change(c["change_30d"], btc["change_30d"])
                     for c in alts[:10] if c.get("change_30d") is not None]
            if top10:
                out["top10_median_vs_btc"] = statistics.median(top10)
        btc_volume = (btc or {}).get("total_volume") or 0
        alt_volume = sum(c.get("total_volume") or 0 for c in alts)
        if btc_volume > 0 and alt_volume > 0:
            out["alt_volume_share"] = alt_volume / (alt_volume + btc_volume) * 100

    history = data.get("btc_history") or {}
    out["btc_rsi"] = history.get("rsi_14d")
    out["btc_roi_30d"] = history.get("roi_30d")

    fear_greed = data.get("fear_greed")
    if fear_greed:
        out["fear_greed"] = fear_greed["value"]
        out["fear_greed_label"] = fear_greed.get("classification") or ""
    return out


# --- alt season conditions ---------------------------------------------------

@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    op: str             # "<", ">" or ">="
    threshold: float
    fmt: Callable[[float], str]
    sources: tuple[str, ...]

    @property
    def target(self) -> str:
        return f"{self.op} {self.fmt(self.threshold)}"

    def display(self, value: float) -> str:
        """Rounded for reading, with more decimals when rounding would land on the wrong
        side of the target: 44.96% is under 45%, so it must not be shown as 45.0%."""
        text, digits = self.fmt(value), 2
        while self.met(float(text.rstrip("%"))) != self.met(value) and digits < 8:
            text = f"{value:.{digits}f}" + ("%" if text.endswith("%") else "")
            digits += 1
        return text

    def met(self, value) -> bool | None:
        if value is None:
            return None
        if self.op == "<":
            return value < self.threshold
        if self.op == ">":
            return value > self.threshold
        return value >= self.threshold


def _pct(v: float) -> str:
    return f"{v:.0f}%" if float(v).is_integer() else f"{v:.1f}%"


CONDITIONS = (
    Condition("btc_dominance", "Bitcoin dominance", "<", 45, _pct, ("global", "pegged")),
    Condition("eth_btc", "ETH/BTC", ">", 0.07, lambda v: f"{v:.4f}".rstrip("0"), ("eth_btc",)),
    Condition("alt_breadth", "Altcoins beating Bitcoin", ">=", 75, _pct, ("top_coins", "pegged")),
    Condition("alt_volume_share", "Altcoin trading", ">", 60, _pct, ("top_coins", "pegged")),
    Condition("fear_greed", "Fear & Greed", ">", 65, lambda v: f"{v:.0f}", ("fear_greed",)),
)


def evaluate(values: dict, stale_sources: set[str] = frozenset()) -> list[dict]:
    """Each condition with its value, whether it is met (None = no data) and staleness."""
    rows = []
    for cond in CONDITIONS:
        value = values.get(cond.key)
        rows.append({
            "key": cond.key,
            "label": cond.label,
            "target": cond.target,
            "threshold": cond.threshold,
            "value": value,
            "display": cond.display(value) if value is not None else "—",
            "met": cond.met(value),
            "stale": bool(stale_sources & set(cond.sources)),
        })
    return rows


def is_alt_season(rows: list[dict]) -> bool:
    return all(row["met"] is True for row in rows)
