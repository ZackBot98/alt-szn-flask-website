"""The dashboard's drawing logic: bar lengths, the altcoin skyline and wording."""

import os
import re
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

from app import display
from app.indicators import CONDITIONS


def row(key, value):
    return {"key": key, "value": value}


@pytest.mark.parametrize("cond", CONDITIONS, ids=lambda c: c.key)
def test_bar_reaches_the_line_exactly_at_the_target(cond):
    assert display.signal_bar(row(cond.key, cond.threshold), cond.threshold) == display.TARGET_AT


@pytest.mark.parametrize("key,threshold,short,past", [
    ("btc_dominance", 45, 46, 44),   # has to fall
    ("eth_btc", 0.07, 0.069, 0.071),
    ("fear_greed", 65, 64, 66),
])
def test_bar_is_on_the_same_side_of_the_line_as_the_signal(key, threshold, short, past):
    assert display.signal_bar(row(key, short), threshold) < display.TARGET_AT
    assert display.signal_bar(row(key, past), threshold) > display.TARGET_AT


def test_bar_stays_on_the_track():
    assert display.signal_bar(row("btc_dominance", 95), 45) == 1.0
    assert display.signal_bar(row("eth_btc", 0.5), 0.07) == 100.0
    assert display.signal_bar(row("eth_btc", None), 0.07) is None


def test_every_target_has_words():
    assert [display.needs(c.target) for c in CONDITIONS] == [
        "under 45%", "over 0.07", "at least 75%", "over 60%", "over 65"]


def test_tally():
    assert display.tally(0, 5) == "None of our five signals is on. It takes all five."
    assert display.tally(1, 5) == "One of our five signals is on. It takes all five."
    assert display.tally(3, 5) == "Three of our five signals are on. It takes all five."
    assert display.tally(5, 5) == "All five of our signals are on."


def test_there_is_a_colour_for_every_count():
    assert len(display.SEASONS) == len(display.SEASONS_DARK) == len(CONDITIONS) + 1


def coins(*vs_btc):
    return [{"symbol": f"C{i}", "name": f"Coin {i}", "change_30d": v - 5, "vs_btc": v}
            for i, v in enumerate(vs_btc)]


def test_skyline_orders_and_scales():
    sky = display.skyline(coins(30, -10, 10, 20))
    assert [b["vs_btc"] for b in sky["bars"]] == [-10, 10, 20, 30]
    assert [b["height"] for b in sky["bars"]] == [0.25, 0.25, 0.5, 0.75]
    assert (sky["up"], sky["down"], sky["beat"], sky["up_in_dollars"]) == (0.75, 0.25, 3, 3)
    assert not any(b["cut"] for b in sky["bars"])


def test_skyline_cuts_a_runaway_coin():
    sky = display.skyline(coins(10, 10, 10, 10, 10, 900))
    assert [b["cut"] for b in sky["bars"]] == [False] * 5 + [True]
    assert sky["bars"][-1]["height"] == sky["up"] == 1.0
    assert sky["bars"][0]["height"] > 0.6
    assert sky["bars"][-1]["vs_btc"] == 900  # the number itself is untouched


def test_skyline_one_sided_and_empty_markets():
    down = display.skyline(coins(-5, -10))
    assert (down["up"], down["down"], down["beat"], down["clear"]) == (0.0, 1.0, 0, 0.0)
    assert display.skyline(coins(5, 10))["down"] == 0.0
    assert display.skyline(coins(0, 0))["beat"] == 0
    assert display.skyline(None) is None


def test_signed_numbers_never_round_to_a_signed_zero():
    env = Environment(loader=FileSystemLoader(Path(__file__).parent.parent / "app" / "templates"))
    signed = env.get_template("_figures.html").module.signed
    shown = {v: str(signed(v)) for v in (12.34, 0.05, 0.012, -0.03, 0.001, 0.0, -18.36, None)}
    assert shown == {12.34: "+12.3%", 0.05: "+0.1%", 0.012: "+0.01%", -0.03: "−0.03%",
                     0.001: "0.0%", 0.0: "0.0%", -18.36: "−18.4%", None: "—"}


def test_stylesheet_files_exist():
    css = os.path.join(os.path.dirname(display.__file__), "static", "css", "site.css")
    with open(css, encoding="utf-8") as f:
        urls = re.findall(r'url\("([^"]+)"\)', f.read())
    assert urls and all(os.path.exists(os.path.join(os.path.dirname(css), u)) for u in urls)


def test_logo_never_blends_into_the_page():
    """The logo's left side is orange, except on the orange page where it would vanish."""
    accents = [display.logo_accent(met) for met in range(6)]
    assert accents == [display.SEASONS[5]] * 5 + [display.SEASONS[4]]
    assert all(accent != field for accent, field in zip(accents, display.SEASONS))
