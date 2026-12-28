"""
How the dashboard draws the numbers from app/indicators.py: the skyline of
altcoins against Bitcoin, the five signal bars and the wording around them.
"""

from __future__ import annotations

# Where the target line sits on every signal bar, as a share of its width. All
# five signals use the same spot, so one vertical line runs through the list.
TARGET_AT = 70.0

# Bitcoin dominance has to fall, so its bar is measured down from this value and
# still grows towards the line. The other signals are measured up from zero.
FALLING_FROM = {"btc_dominance": 80.0}

# The site's colour for 0 to 5 signals on, from cold to hot. The logo's own colour is the first, violet.
SEASONS = ("#a9a3ea", "#7cb4f4", "#55cbc9", "#86d072", "#f6c52e", "#ff7d47")
# The same colours deep enough for white text, for dark mode.
SEASONS_DARK = ("#4b4696", "#1f5796", "#146f70", "#2f6b2b", "#7d5c00", "#a23c14")
INK = "#211b45"
# The orange side of the logo, which turns yellow when the page itself is orange.
_ORANGE, _YELLOW = SEASONS[5], SEASONS[4]

_WORDS = ("none", "one", "two", "three", "four", "five")
_NEEDS = {"<": "under", ">": "over", ">=": "at least"}


def logo_accent(met: int) -> str:
    """Colour of the logo's left side on a page with this many signals on."""
    return _YELLOW if SEASONS[met] == _ORANGE else _ORANGE


def signal_bar(row: dict, threshold: float) -> float | None:
    """Bar length in percent of the track. It reaches TARGET_AT exactly at the threshold."""
    if row["value"] is None:
        return None
    start = FALLING_FROM.get(row["key"], 0.0)
    length = (row["value"] - start) / (threshold - start) * TARGET_AT
    return round(min(max(length, 1.0), 100.0), 2)


def needs(target: str) -> str:
    """'< 45%' -> 'under 45%'."""
    op, value = target.split(" ", 1)
    return f"{_NEEDS[op]} {value}"


def tally(met: int, total: int) -> str:
    """The sentence under the verdict."""
    total_word = _WORDS[total]
    if met == total:
        return f"All {total_word} of our signals are on."
    count = _WORDS[met].capitalize()
    verb = "is" if met < 2 else "are"
    return f"{count} of our {total_word} signals {verb} on. It takes all {total_word}."


def skyline(coins: list[dict]) -> dict | None:
    """
    Altcoins from worst to best against Bitcoin, with bar heights as a share of
    the chart. A runaway coin is cut off (and marked) so it can't flatten the rest.
    """
    if not coins:
        return None
    coins = sorted(coins, key=lambda c: c["vs_btc"])
    gains = sorted((c["vs_btc"] for c in coins if c["vs_btc"] > 0), reverse=True)
    high = gains[0] if gains else 0.0
    if len(gains) >= 5 and high > 2 * gains[4]:
        high = 1.5 * gains[4]
    low = max(0.0, -coins[0]["vs_btc"])
    span = (high + low) or 1.0

    bars = [{
        **coin,
        "beat": coin["vs_btc"] > 0,
        "height": round(min(abs(coin["vs_btc"]), high if coin["vs_btc"] > 0 else low) / span, 4),
        "cut": coin["vs_btc"] > high,
    } for coin in coins]
    # The headline sits over the left three quarters of the chart; this is how much
    # of the space above the line stays empty there.
    left = bars[: round(len(bars) * 0.78)]
    tallest_left = max((b["height"] for b in left if b["beat"]), default=0.0)
    return {
        "bars": bars,
        "up": round(high / span, 4),
        "down": round(low / span, 4),
        "clear": round(max(high / span - tallest_left, 0.0), 4),
        "beat": sum(1 for b in bars if b["beat"]),
        "up_in_dollars": sum(1 for b in bars if b["change_30d"] > 0),
    }
