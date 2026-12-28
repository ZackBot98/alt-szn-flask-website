from datetime import datetime, timedelta, timezone

import pytest

from app.cache import MarketDataCache, SNAPSHOT_VERSION
from app.config import _max_gap_hours
from app.indicators import (
    CONDITIONS, derive, evaluate, is_alt_season, price_change_over, relative_change, wilder_rsi,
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


def test_price_change_over_uses_point_nearest_30_days_back():
    day = 86_400_000
    prices = [(i * day, 100.0 + i) for i in range(60)]
    assert price_change_over(prices, 30) == pytest.approx((159 / 129 - 1) * 100)
    assert price_change_over(prices[:5], 30) is None  # history too short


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
    assert v["btc_dominance"] == pytest.approx(62.5)   # 1T / 1.6T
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


def test_missing_sources_give_none_not_zero():
    v = derive({"global": raw_data()["global"]})
    assert v["btc_dominance_standard"] == 50.0
    for key in ("btc_dominance", "eth_btc", "alt_breadth", "alt_volume_share", "btc_rsi", "fear_greed"):
        assert v[key] is None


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
    assert SNAPSHOT_VERSION == 2


# --- sources -----------------------------------------------------------------

class FakeClient:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, endpoint, params=None):
        self.calls.append((endpoint, params))
        handler = self.routes.get((endpoint, (params or {}).get("category")))
        return handler(params) if callable(handler) else handler


def test_pegged_assets_sums_ranked_coins_once():
    stables = [{"id": "tether", "market_cap": 100.0, "market_cap_rank": 3},
               {"id": "tiny-usd", "market_cap": 5.0, "market_cap_rank": None}]
    tokenized = [{"id": "tether-gold", "market_cap": 7.0, "market_cap_rank": 26},
                 {"id": "tether", "market_cap": 100.0, "market_cap_rank": 3}]
    client = FakeClient({("coins/markets", "stablecoins"): stables,
                         ("coins/markets", "tokenized-products"): tokenized})
    out = MarketSources(client, "https://example.test").pegged_assets()
    assert out["ids"] == ["tether", "tether-gold", "tiny-usd"]
    assert out["market_cap_usd"] == 107.0
    assert out["stablecoin_market_cap_usd"] == 100.0 and out["tokenized_market_cap_usd"] == 7.0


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


def test_btc_history_uses_daily_closes():
    day = 86_400_000
    prices = [[i * day, 100.0 + i] for i in range(366)]
    client = FakeClient({("coins/bitcoin/market_chart", None): {"prices": prices}})
    out = MarketSources(client, "https://example.test").btc_history()
    assert out["rsi_14d"] == 100.0
    assert out["roi_30d"] == pytest.approx((465 / 435 - 1) * 100)
    assert client.calls[0][1]["interval"] == "daily"


def test_full_refresh_costs_seven_coingecko_calls():
    client = FakeClient({
        ("global", None): {"data": {"total_market_cap": {"usd": 1}, "market_cap_percentage": {"btc": 50}}},
        ("simple/price", None): {"ethereum": {"btc": 0.03}},
        ("coins/bitcoin/market_chart", None): {"prices": [[i * 86_400_000, 1.0 + i] for i in range(40)]},
        ("coins/markets", None): [{"id": "bitcoin"}],
        ("coins/markets", "stablecoins"): lambda p: [{"id": f"s{p['page']}{i}"} for i in range(250 if p["page"] == 1 else 60)],
        ("coins/markets", "tokenized-products"): [{"id": "gold"}],
    })
    sources = MarketSources(client, "https://example.test")
    for key, fetch in sources.as_dict().items():
        if key != "fear_greed":
            fetch()
    assert len(client.calls) == 7
