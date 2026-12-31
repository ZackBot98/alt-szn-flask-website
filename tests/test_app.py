import re
from datetime import datetime, timedelta, timezone

import pytest

from app import EXTENSION_KEY, create_app
from app.cache import MarketDataCache
from app.coingecko import CoinGeckoClient, RateLimiter, UsageTracker
from app.scheduler import RefreshScheduler, next_pull_time, previous_pull_time, refresh_due

PULLS = (14, 22)


def coin(cid, change, volume=1e9, cap=1e10):
    return {"id": cid, "symbol": cid[:4].upper(), "name": cid, "market_cap": cap,
            "total_volume": volume, "change_30d": change}


def raw_data(**overrides):
    """Raw source values shaped like app/sources.py output."""
    alts = [coin(f"alt{i}", -10.0, volume=2e8) for i in range(60)]
    values = {
        "global": {"btc_dominance_pct": 50.0},
        "eth_btc": 0.0345,
        "btc_history": {"rsi_14d": 41.2},
        "top_coins": [coin("bitcoin", -20.0, volume=3e10, cap=1e12), coin("tether", 0.0, volume=9e10, cap=4e11)] + alts,
        "pegged": {"ids": ["tether"]},
        "fear_greed": {"value": 61, "classification": "Greed"},
    }
    values.update(overrides)
    return values


def good_fetchers(**overrides):
    return {key: (lambda v=value: v) for key, value in raw_data(**overrides).items()}


@pytest.fixture
def make_app(tmp_path):
    def _make(fetchers=None, refresh=True):
        app = create_app(
            {"ENABLE_SCHEDULER": False, "CACHE_SNAPSHOT_PATH": str(tmp_path / "snap.json"), "TESTING": True},
            fetchers=fetchers or good_fetchers(),
        )
        if refresh:
            app.extensions[EXTENSION_KEY].cache.refresh()
        return app
    return _make


# --- routes ------------------------------------------------------------------

def test_index_renders_cached_data(make_app):
    client = make_app().test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "<strong>62.5%</strong>" in body  # BTC dominance excluding stablecoins: 1T / (1T + 0.6T)
    assert "Not yet." in body
    assert "One of our five signals is on." in body
    assert resp.headers["X-Content-Type-Options"] == "nosniff"


def test_index_is_503_until_first_refresh(make_app):
    resp = make_app(refresh=False).test_client().get("/")
    assert resp.status_code == 503
    assert resp.headers["Retry-After"] == "60"
    body = resp.get_data(as_text=True)
    assert "<h1>Loading</h1>" in body
    assert '<meta http-equiv="refresh" content="5">' in body


def test_only_the_loading_page_reloads_itself(make_app):
    client = make_app().test_client()
    for path in ("/", "/methodology", "/changelog", "/nope"):
        assert "http-equiv" not in client.get(path).get_data(as_text=True), path


def test_versioned_files_are_cached_for_good_and_others_are_not(make_app):
    client = make_app().test_client()
    assert "immutable" in client.get("/static/css/site.css?v=abc").headers["Cache-Control"]
    assert "immutable" in client.get("/static/fonts/besley.woff2").headers["Cache-Control"]
    assert "immutable" not in client.get("/static/css/site.css").headers["Cache-Control"]
    assert "immutable" not in client.get("/static/nope.css?v=abc").headers.get("Cache-Control", "")


def test_healthz_is_200_even_without_data(make_app):
    resp = make_app(refresh=False).test_client().get("/healthz")
    assert resp.status_code == 200
    assert resp.get_json()["data"] == "warming_up"


def test_healthz_reports_ok_after_refresh(make_app):
    body = make_app().test_client().get("/healthz").get_json()
    assert body["status"] == "ok" and body["data"] == "ok"


def test_status_json(make_app):
    body = make_app().test_client().get("/status").get_json()
    assert body["status"] == "healthy"
    assert body["cache"]["failed_keys_last_refresh"] == []
    assert body["pull_schedule"]["daily_times"] == [14, 22]
    assert "COINGECKO_API_KEY" not in str(body)


@pytest.mark.parametrize("path,mimetype", [
    ("/robots.txt", "text/plain"),
    ("/sitemap.xml", "application/xml"),
    ("/manifest.json", "application/json"),
    ("/favicon.ico", "image/vnd.microsoft.icon"),
    ("/static/images/icon.svg", "image/svg+xml"),
    ("/static/images/icon-512.png", "image/png"),
    ("/static/css/site.css", "text/css"),
    ("/og-image.png", "image/png"),
    ("/methodology", "text/html"),
])
def test_static_routes(make_app, path, mimetype):
    resp = make_app().test_client().get(path)
    assert resp.status_code == 200
    assert resp.mimetype == mimetype


def test_changelog(make_app):
    assert make_app().test_client().get("/changelog").status_code == 200


# --- cache -------------------------------------------------------------------

def test_failed_fetch_keeps_previous_value(tmp_path):
    state = {"eth": 0.05}
    fetchers = good_fetchers()
    fetchers["eth_btc_ratio"] = lambda: state["eth"]
    cache = MarketDataCache(fetchers, str(tmp_path / "snap.json"))
    cache.refresh()
    state["eth"] = None
    snap = cache.refresh()
    assert snap.data["eth_btc_ratio"] == 0.05
    assert snap.failed_keys == ("eth_btc_ratio",)


def test_total_failure_keeps_snapshot_and_timestamp(tmp_path):
    cache = MarketDataCache(good_fetchers(), str(tmp_path / "snap.json"))
    first = cache.refresh()
    cache.fetchers = {key: (lambda: None) for key in cache.fetchers}
    assert cache.refresh() is first
    assert cache.last_attempt_ok is False


def test_fetcher_exception_is_contained(tmp_path):
    fetchers = good_fetchers()
    fetchers["bitcoin_rsi"] = lambda: 1 / 0
    snap = MarketDataCache(fetchers, str(tmp_path / "snap.json")).refresh()
    assert "bitcoin_rsi" in snap.failed_keys and snap.ready


def test_snapshot_round_trip(tmp_path):
    path = str(tmp_path / "snap.json")
    original = MarketDataCache(good_fetchers(), path).refresh()
    restored = MarketDataCache({}, path)
    assert restored.load_snapshot()
    assert restored.snapshot().data == original.data
    assert restored.snapshot().refreshed_at == original.refreshed_at


def test_corrupt_snapshot_is_ignored(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text("{not json")
    assert MarketDataCache({}, str(path)).load_snapshot() is False


# --- schedule ----------------------------------------------------------------

def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def test_next_and_previous_pull_times():
    assert next_pull_time(utc(2026, 1, 1, 10), PULLS) == utc(2026, 1, 1, 14)
    assert next_pull_time(utc(2026, 1, 1, 14), PULLS) == utc(2026, 1, 1, 22)
    assert next_pull_time(utc(2026, 1, 1, 23), PULLS) == utc(2026, 1, 2, 14)
    assert previous_pull_time(utc(2026, 1, 1, 10), PULLS) == utc(2025, 12, 31, 22)
    assert previous_pull_time(utc(2026, 1, 1, 14), PULLS) == utc(2026, 1, 1, 14)


def test_refresh_due():
    now = utc(2026, 1, 1, 15)
    assert refresh_due(None, now, PULLS)
    assert refresh_due(utc(2026, 1, 1, 13, 59), now, PULLS)
    assert not refresh_due(utc(2026, 1, 1, 14, 2), now, PULLS)


def test_scheduler_tick_refreshes_when_due_and_sleeps_until_next_pull(tmp_path):
    cache = MarketDataCache(good_fetchers(), str(tmp_path / "snap.json"))
    scheduler = RefreshScheduler(cache, PULLS)
    wait = scheduler._tick(datetime.now(timezone.utc))
    assert cache.snapshot().ready
    assert timedelta(0) < wait <= timedelta(hours=24)


def test_scheduler_retries_sooner_after_total_failure(tmp_path):
    cache = MarketDataCache({"market_data": lambda: None}, str(tmp_path / "snap.json"))
    scheduler = RefreshScheduler(cache, PULLS, retry_minutes=15)
    assert scheduler._tick(datetime.now(timezone.utc)) <= timedelta(minutes=15)


def test_scheduler_waits_a_minute_then_backs_off_while_there_is_nothing_to_show(tmp_path, monkeypatch):
    monkeypatch.setattr("app.scheduler.next_pull_time", lambda now, hours: now + timedelta(hours=8))
    cache = MarketDataCache({"top_coins": lambda: None}, str(tmp_path / "snap.json"))
    scheduler = RefreshScheduler(cache, PULLS, retry_minutes=15)
    waits = [scheduler._tick(datetime.now(timezone.utc)) for _ in range(9)]
    assert waits[:3] == [timedelta(minutes=m) for m in (1, 2, 4)]
    assert waits[-1] == timedelta(hours=1)


def test_scheduler_retries_only_the_source_that_failed(tmp_path, monkeypatch):
    monkeypatch.setattr("app.scheduler.next_pull_time", lambda now, hours: now + timedelta(hours=8))
    calls, answer = [], {"eth_btc": None}
    fetchers = {key: (lambda k=key, v=value: (calls.append(k), answer.get(k, v))[1])
                for key, value in raw_data().items()}
    cache = MarketDataCache(fetchers, str(tmp_path / "snap.json"))
    scheduler = RefreshScheduler(cache, PULLS, retry_minutes=15)

    assert scheduler._tick(datetime.now(timezone.utc)) == timedelta(minutes=15)
    first = cache.snapshot()
    assert first.failed_keys == ("eth_btc",) and "eth_btc" not in first.data

    calls.clear()
    assert scheduler._tick(datetime.now(timezone.utc)) == timedelta(minutes=30)
    assert calls == ["eth_btc"]

    answer["eth_btc"] = 0.05
    assert scheduler._tick(datetime.now(timezone.utc)) > timedelta(hours=7)
    snap = cache.snapshot()
    assert snap.data["eth_btc"] == 0.05 and not snap.failed_keys
    # The other figures are still from the first pull, but the share image must be redrawn.
    assert snap.refreshed_at == first.refreshed_at and snap.changed_at > first.changed_at


def test_refresher_starts_with_the_first_request_and_only_once(tmp_path):
    # Not in create_app(): under gunicorn --preload that runs in the wrong process.
    app = create_app({"CACHE_SNAPSHOT_PATH": str(tmp_path / "snap.json"), "TESTING": True,
                      "ENABLE_SCHEDULER": True}, fetchers=good_fetchers())
    scheduler = app.extensions[EXTENSION_KEY].scheduler
    try:
        assert not scheduler.running
        client = app.test_client()
        client.get("/healthz")
        assert scheduler.running
        thread = scheduler._thread
        client.get("/healthz")
        assert scheduler._thread is thread
    finally:
        scheduler.stop()


# --- indicators & client -----------------------------------------------------

class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._body = body
        self.headers = headers or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return self.responses.pop(0)


def make_client(responses, monthly=10000):
    session = FakeSession(responses)
    client = CoinGeckoClient("https://example.test/", "key", RateLimiter(1000),
                             UsageTracker(monthly, 1.0), session=session, sleep=lambda s: None)
    return client, session


def test_client_retries_429_then_succeeds():
    client, session = make_client([FakeResponse(429, headers={"Retry-After": "1"}), FakeResponse(200, {"ok": 1})])
    assert client.get("global") == {"ok": 1}
    assert session.calls == 2
    assert session.headers["x-cg-demo-api-key"] == "key"


def test_client_returns_none_on_error_and_respects_budget():
    client, session = make_client([FakeResponse(500), FakeResponse(200, {})], monthly=1)
    assert client.get("global") is None
    assert client.get("global") is None  # budget of 1 used up
    assert session.calls == 1


@pytest.mark.parametrize("lost, sentence", [
    ({}, None),
    ({"fear_greed": None}, "1 of the signals has no data right now, so it counts as off until the next update."),
    ({"pegged": None}, "3 of the signals have no data right now, so they count as off until the next update."),
])
def test_page_says_when_signals_have_no_data(make_app, lost, sentence):
    body = make_app(good_fetchers(**lost)).test_client().get("/").get_data(as_text=True)
    assert (sentence in body) if sentence else ("no data right now" not in body)


def test_signal_rows_follow_the_condition(make_app):
    # ETH/BTC 0.0345 is below its 0.07 target, so its row must read as off.
    body = make_app().test_client().get("/").get_data(as_text=True)
    eth_row = body[body.index(">ETH/BTC</a></h3>"):body.index("needs over 0.07")]
    assert "<b>Off</b>" in eth_row and "<b>On</b>" not in eth_row and 'class="track on"' not in eth_row


def test_each_signal_links_to_its_explanation(make_app):
    client = make_app().test_client()
    links = re.findall(r'<h3><a href="/methodology#([\w-]+)">', client.get("/").get_data(as_text=True))
    explained = client.get("/methodology").get_data(as_text=True)
    assert len(links) == 5 and all(f'id="{key}"' in explained for key in links)


def test_home_page_says_what_alt_season_is(make_app):
    body = make_app().test_client().get("/").get_data(as_text=True)
    assert "What is alt season?" in body and "altcoin season" in body
    assert "https://www.tiktok.com/@thealtsignal1" in body
