from datetime import datetime, timedelta, timezone

import pytest

from app.cache import MarketDataCache, SNAPSHOT_VERSION
from app.config import _max_gap_hours
from app.indicators import (
    CONDITIONS, derive, evaluate, is_alt_season, relative_change, wilder_rsi,
)
from app.sources import MarketSources

from test_app import coin, good_fetchers, raw_data


# --- calculations ------------------------------------------------------------

def test_wilder_rsi_properties():
    assert wilder_rsi([float(p) for p in range(1, 40)]) == 100.0
    assert wilder_rsi([float(p) for p in range(40, 1, -1)]) == 0.0
    assert wilder_rsi([100.0, 101.0] * 20) == pytest.approx(50, abs=3)  # equal ups and downs
    assert wilder_rsi([1.0] * 10) is None  # not enough closes


def test_wilder_rsi_first_value_by_hand():
    closes = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89,
              46.03, 45.61, 46.28, 46.28]
    # 14 changes: gains sum 3.34, losses sum 1.40 -> RS = 3.34 / 1.40 -> RSI 70.46
    assert wilder_rsi(closes) == pytest.approx(100 - 100 / (1 + 3.34 / 1.40), abs=0.01)


def test_wilder_rsi_smooths_with_one_fourteenth():
    closes = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89,
              46.03, 45.61, 46.28, 46.28, 46.00]
    gain, loss = 3.34 / 14, 1.40 / 14
    gain, loss = gain * 13 / 14, (loss * 13 + 0.28) / 14  # next change is -0.28
    assert wilder_rsi(closes) == pytest.approx(100 - 100 / (1 + gain / loss), abs=0.01)


def test_relative_change_is_measured_in_btc():
    # Regression: ETH -16.8% and BTC -28.0% in USD means ETH gained ~15.6% vs BTC.
    assert relative_change(-16.82, -28.02) == pytest.approx(15.56, abs=0.01)
    assert relative_change(-20.0, -20.0) == pytest.approx(0)


def test_max_gap_hours_wraps_past_midnight():
    assert _max_gap_hours((14, 22)) == 16
    assert _max_gap_hours((0, 6, 12, 18)) == 6
    assert _max_gap_hours((9,)) == 24


# --- derive ------------------------------------------------------------------

def test_dominance_excludes_pegged_assets():
    v = derive(raw_data())
    assert v["btc_dominance_standard"] == 50.0
    assert v["btc_dominance"] == pytest.approx(62.5)   # 1T / (1T + 0.6T)
    assert v["altcoin_market_cap"] == pytest.approx(0.6e12)
    assert v["altcoin_dominance"] == pytest.approx(37.5)
    assert v["pegged_share"] == pytest.approx(20.0)


def test_breadth_counts_alts_that_beat_btc_not_usd_gains():
    # Every alt is down 10% in USD while BTC is down 20%: all of them beat BTC.
    v = derive(raw_data())
    assert v["alt_breadth"] == 100.0
    assert v["alt_breadth_count"] == 50
    assert v["top10_median_vs_btc"] == pytest.approx(12.5)


def test_breadth_excludes_stablecoins_and_needs_enough_coins():
    data = raw_data()
    # The stablecoin (0% change, so it "beats" BTC) must not be counted.
    data["top_coins"] = [coin("bitcoin", 10.0, volume=3e10), coin("tether", 0.0)] + \
        [coin(f"alt{i}", 5.0) for i in range(50)]
    assert derive(data)["alt_breadth"] == 0.0
    data["top_coins"] = data["top_coins"][:30]
    assert derive(data)["alt_breadth"] is None


def test_volume_share_excludes_stablecoins():
    v = derive(raw_data())
    alt_volume = 60 * 2e8
    assert v["alt_volume_share"] == pytest.approx(alt_volume / (alt_volume + 3e10) * 100)


def test_volume_share_looks_at_the_largest_250_coins_only():
    data = raw_data()
    data["top_coins"] += [coin(f"small{i}", 0.0, volume=0, cap=1e6) for i in range(300)]
    before = derive(data)["alt_volume_share"]
    data["top_coins"][-1]["total_volume"] = 9e11  # a wash-traded token far down the list
    assert derive(data)["alt_volume_share"] == before


def test_implausibly_low_bitcoin_volume_is_not_used():
    # 26 May 2026: CoinGecko reported $0.22B of Bitcoin volume, and altcoins got 98.9%.
    data = raw_data()
    data["top_coins"][0]["total_volume"] = 0.00014 * 1e12
    v = derive(data)
    assert v["alt_volume_share"] is None and v["btc_dominance"] == pytest.approx(62.5)
    data["top_coins"][0]["total_volume"] = 0.0072 * 1e12  # the quietest real day of the year
    assert derive(data)["alt_volume_share"] == pytest.approx(1.2 / (1.2 + 0.72) * 100)


def test_market_shares_add_up_and_ignore_coingeckos_total():
    v = derive(raw_data(**{"global": {"btc_dominance_pct": 99.0}}))
    assert v["btc_dominance"] == pytest.approx(62.5) and v["btc_dominance_standard"] == 99.0
    # Bitcoin, altcoins and pegged assets are the whole list: 1T + 0.6T + 0.4T.
    assert v["altcoin_market_cap"] / 2e12 * 100 + v["pegged_share"] + 1e12 / 2e12 * 100 == pytest.approx(100)


def test_bitcoins_change_is_the_one_the_coins_are_compared_with():
    v = derive(raw_data())
    assert v["btc_roi_30d"] == -20.0
    for c in v["alt_performance"]:
        assert (1 + c["vs_btc"] / 100) * (1 + v["btc_roi_30d"] / 100) == pytest.approx(1 + c["change_30d"] / 100)


def test_missing_sources_give_none_not_zero():
    v = derive({"global": raw_data()["global"]})
    assert v["btc_dominance_standard"] == 50.0
    for key in ("btc_dominance", "eth_btc", "alt_breadth", "alt_volume_share", "btc_rsi", "fear_greed"):
        assert v[key] is None
    # Without the list of pegged assets, stablecoins would pass for altcoins.
    v = derive({**raw_data(), "pegged": None})
    for key in ("btc_dominance", "altcoin_market_cap", "pegged_share", "alt_breadth", "alt_volume_share"):
        assert v[key] is None
    assert v["btc_roi_30d"] == -20.0


# --- conditions --------------------------------------------------------------

def test_evaluate_and_alt_season():
    values = {"btc_dominance": 40, "eth_btc": 0.08, "alt_breadth": 80,
              "alt_volume_share": 65, "fear_greed": 70}
    rows = evaluate(values)
    assert len(rows) == len(CONDITIONS) == 5
    assert all(r["met"] for r in rows) and is_alt_season(rows)
    rows = evaluate({**values, "alt_breadth": 74})
    assert not is_alt_season(rows)
    rows = evaluate({**values, "fear_greed": None})
    assert rows[-1]["met"] is None and rows[-1]["display"] == "—"
    assert not is_alt_season(rows)


@pytest.mark.parametrize("key, value, shown", [
    ("btc_dominance", 44.96, "44.96%"),    # on: must not read "45.0%, needs under 45%"
    ("btc_dominance", 44.94, "44.9%"),
    ("alt_volume_share", 60.03, "60.03%"),
    ("alt_volume_share", 59.97, "60.0%"),  # off, and 60.0% isn't over 60%
    ("eth_btc", 0.07003, "0.07003"),
    ("eth_btc", 0.0318, "0.0318"),
])
def test_rounding_never_contradicts_the_signal(key, value, shown):
    row = next(r for r in evaluate({key: value}) if r["key"] == key)
    assert row["display"] == shown


def test_evaluate_marks_stale_conditions():
    rows = evaluate({"fear_greed": 70}, stale_sources={"fear_greed"})
    by_key = {r["key"]: r for r in rows}
    assert by_key["fear_greed"]["stale"] and not by_key["eth_btc"]["stale"]


# --- cache staleness & versioning --------------------------------------------

def test_stale_sources_tracks_each_source(tmp_path):
    state = {"eth": 0.05}
    fetchers = good_fetchers()
    fetchers["eth_btc"] = lambda: state["eth"]
    cache = MarketDataCache(fetchers, str(tmp_path / "snap.json"))
    cache.refresh()
    state["eth"] = None
    snap = cache.refresh()
    later = datetime.now(timezone.utc) + timedelta(hours=1)
    assert snap.stale_sources(later, max_age_hours=0.5) == set(snap.updated_at)
    # eth_btc kept its first timestamp; the others were refreshed again.
    assert snap.updated_at["eth_btc"] < snap.updated_at["global"]


def test_old_snapshot_version_is_ignored(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text('{"data": {"market_data": {}}, "refreshed_at": "2026-01-01T00:00:00+00:00"}')
    assert MarketDataCache({}, str(path)).load_snapshot() is False
    assert SNAPSHOT_VERSION == 3


# --- sources -----------------------------------------------------------------

class FakeClient:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, endpoint, params=None):
        self.calls.append((endpoint, params))
        handler = self.routes.get((endpoint, (params or {}).get("category")))
        return handler(params) if callable(handler) else handler


def test_pegged_assets_lists_both_categories_once():
    client = FakeClient({("coins/markets", "stablecoins"): [{"id": "tether"}, {"id": "tiny-usd"}],
                         ("coins/markets", "tokenized-products"): [{"id": "tether-gold"}, {"id": "tether"}]})
    out = MarketSources(client, "https://example.test").pegged_assets()
    assert out == {"ids": ["tether", "tether-gold", "tiny-usd"]}


def test_pegged_assets_fails_whole_on_any_failed_page():
    client = FakeClient({("coins/markets", "stablecoins"): [{"id": "tether"}],
                         ("coins/markets", "tokenized-products"): None})
    assert MarketSources(client, "https://example.test").pegged_assets() is None


def test_top_coins_requires_bitcoin_and_trims_fields():
    rows = [{"id": "bitcoin", "symbol": "btc", "name": "Bitcoin", "market_cap": 1, "total_volume": 2,
             "price_change_percentage_30d_in_currency": -3.0, "image": "x"}]
    client = FakeClient({("coins/markets", None): rows})
    out = MarketSources(client, "https://example.test").top_coins()
    assert out == [{"id": "bitcoin", "symbol": "BTC", "name": "Bitcoin", "market_cap": 1,
                    "total_volume": 2, "change_30d": -3.0}]
    client = FakeClient({("coins/markets", None): rows[:0]})
    assert MarketSources(client, "https://example.test").top_coins() is None


def test_top_coins_reads_four_pages_and_drops_repeats():
    def page(params):
        p = params["page"]
        rows = [{"id": f"c{p}-{i}", "market_cap": 1} for i in range(250)]
        rows[0] = {"id": "bitcoin"} if p == 1 else {"id": f"c{p - 1}-249", "market_cap": 1}  # slipped a page
        return rows
    client = FakeClient({("coins/markets", None): page})
    out = MarketSources(client, "https://example.test").top_coins()
    assert len(client.calls) == 4 and len(out) == 997 == len({c["id"] for c in out})
    client = FakeClient({("coins/markets", None): lambda p: page(p) if p["page"] < 3 else None})
    assert MarketSources(client, "https://example.test").top_coins() is None


def test_btc_history_uses_daily_closes():
    day = 86_400_000
    client = FakeClient({("coins/bitcoin/market_chart", None): {"prices": [[i * day, 100.0 + i] for i in range(366)]}})
    assert MarketSources(client, "https://example.test").btc_history() == {"rsi_14d": 100.0}
    assert client.calls[0][1]["interval"] == "daily"


def test_full_refresh_costs_ten_coingecko_calls():
    client = FakeClient({
        ("global", None): {"data": {"market_cap_percentage": {"btc": 50}}},
        ("simple/price", None): {"ethereum": {"btc": 0.03}},
        ("coins/bitcoin/market_chart", None): {"prices": [[i * 86_400_000, 1.0 + i] for i in range(40)]},
        ("coins/markets", None): lambda p: [{"id": f"c{p['page']}-{i}" if i or p["page"] > 1 else "bitcoin"} for i in range(250)],
        ("coins/markets", "stablecoins"): lambda p: [{"id": f"s{p['page']}{i}"} for i in range(250 if p["page"] == 1 else 60)],
        ("coins/markets", "tokenized-products"): [{"id": "gold"}],
    })
    sources = MarketSources(client, "https://example.test")
    for key, fetch in sources.as_dict().items():
        if key != "fear_greed":
            assert fetch(), key
    assert len(client.calls) == 10
