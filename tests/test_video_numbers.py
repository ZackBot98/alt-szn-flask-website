"""The TikTok videos must quote the same numbers as the website (video_studio/pull_data.py)."""

import importlib.util
from pathlib import Path

import pytest

from app import indicators
from app.indicators import CONDITIONS
from test_app import coin, good_fetchers, make_app, raw_data  # noqa: F401  (make_app is a fixture)

SCRIPT = Path(__file__).parent.parent / "video_studio" / "pull_data.py"


@pytest.fixture(scope="module")
def pull_data():
    spec = importlib.util.spec_from_file_location("pull_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fear_greed, on", [(61, False), (80, True)])
def test_reads_every_signal_from_the_home_page(make_app, pull_data, fear_greed, on):
    """If this fails after a change to index.html, update read_site() in video_studio/pull_data.py."""
    fetchers = good_fetchers(fear_greed={"value": fear_greed, "classification": "Greed"})
    site = pull_data.read_site(make_app(fetchers).test_client().get("/").get_data(as_text=True))
    assert list(site["signals"]) == [c.label for c in CONDITIONS]
    assert site["signals"]["Bitcoin dominance"] == {"shown": "62.5%", "on": False, "status": "Off, needs under 45%"}
    assert site["signals"]["Fear & Greed"]["shown"] == str(fear_greed)
    assert site["signals"]["Fear & Greed"]["on"] is on
    assert site["answer"] == "Not yet."
    assert site["updated"].startswith("Updated ") and site["updated"].endswith(" UTC")
    assert site["altcoins"] == "All 50 of the biggest altcoins beat Bitcoin over the past 30 days."
    assert site["other"]["Bitcoin over 30 days"] == "−20.0%"
    assert site["other"]["Bitcoin dominance, as usually quoted"] == "50.0%"


def test_reads_missing_figures(make_app, pull_data):
    page = make_app(good_fetchers(eth_btc=None)).test_client().get("/").get_data(as_text=True)
    assert pull_data.read_site(page)["signals"]["ETH/BTC"] == {"shown": "—", "on": False, "status": "No data yet"}


def test_uses_the_websites_formulas(pull_data):
    video, sources = pull_data.site_code(newest=False)
    assert video.derive(raw_data()) == indicators.derive(raw_data())
    assert [c.target for c in video.CONDITIONS] == [c.target for c in CONDITIONS]
    assert hasattr(sources, "MarketSources")
