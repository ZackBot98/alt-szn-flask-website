"""What search engines and link previews see."""

import io
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser

import pytest
from PIL import Image

from app import EXTENSION_KEY, og_image
from app.seo import DESCRIPTION_LIMIT, home_page, update_frequency
from test_app import good_fetchers, make_app  # noqa: F401  (make_app is a fixture)

SITE = "https://www.thealtsignal.com"


class HeadParser(HTMLParser):
    """Collects <meta>, <link>, <script src> and the JSON-LD block of a page."""

    def __init__(self):
        super().__init__()
        self.meta, self.links, self.scripts, self.h1 = [], [], [], 0
        self.title, self.json_ld = "", None
        self._in = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta":
            self.meta.append(a)
        elif tag == "link":
            self.links.append(a)
        elif tag == "script":
            if a.get("src"):
                self.scripts.append(a["src"])
            if a.get("type") == "application/ld+json":
                self._in = "ld"
        elif tag == "title":
            self._in = "title"
        elif tag == "h1":
            self.h1 += 1

    def handle_endtag(self, tag):
        if tag in ("script", "title"):
            self._in = None

    def handle_data(self, data):
        if self._in == "title":
            self.title += data
        elif self._in == "ld":
            self.json_ld = json.loads(data)

    def content(self, key, value):
        return [m.get("content") for m in self.meta if m.get(key) == value]

    def link(self, rel):
        return [l.get("href") for l in self.links if l.get("rel") == rel]


def parse(resp):
    parser = HeadParser()
    parser.feed(resp.get_data(as_text=True))
    return parser


# --- the dashboard --------------------------------------------------------------

def test_dashboard_head(make_app):
    app = make_app()
    head = parse(app.test_client().get("/"))
    assert head.title == "Is It Alt Season? Altcoin Season Indicators | The Alt Signal"
    assert head.content("name", "description") == [
        "Not alt season: 1 of 5 signals met on "
        + _day(app) + ". BTC dominance 62.5% (ex-stablecoins), ETH/BTC 0.0345, "
        "100% of top alts beating BTC, Fear & Greed 61."
    ]
    viewports = head.content("name", "viewport")
    assert viewports == ["width=device-width, initial-scale=1"]  # one, and zoom allowed
    assert head.link("canonical") == [f"{SITE}/"]
    assert head.content("property", "og:url") == [f"{SITE}/"]
    assert head.content("property", "og:title") == ["Not alt season: 1 of 5 signals met"]
    [image] = head.content("property", "og:image")
    assert re.fullmatch(rf"{re.escape(SITE)}/og-image\.png\?v=\d+", image)
    assert head.content("name", "twitter:card") == ["summary_large_image"]
    assert head.h1 == 1
    # No render-blocking Tailwind CDN; the built stylesheet carries a content hash.
    assert not any("cdn.tailwindcss.com" in src for src in head.scripts)
    [css] = head.link("stylesheet")
    assert re.fullmatch(r"/static/css/site\.css\?v=[0-9a-f]{10}", css)


def _day(app):
    refreshed = app.extensions[EXTENSION_KEY].cache.snapshot().refreshed_at
    return f"{refreshed.day} {refreshed:%b %Y}"


def test_dashboard_structured_data(make_app):
    app = make_app()
    graph = {node["@type"]: node for node in parse(app.test_client().get("/")).json_ld["@graph"]}
    assert graph["WebSite"]["name"] == "The Alt Signal"
    assert graph["WebSite"]["url"] == f"{SITE}/"
    assert graph["Organization"]["logo"] == f"{SITE}/static/images/icon-512.png"
    assert graph["WebPage"]["dateModified"].endswith("Z")
    assert "aggregateRating" not in json.dumps(graph)


def test_site_url_setting(make_app, tmp_path):
    from app import create_app

    app = create_app({"ENABLE_SCHEDULER": False, "CACHE_SNAPSHOT_PATH": str(tmp_path / "s.json"),
                      "TESTING": True, "SITE_URL": "https://example.org"}, fetchers=good_fetchers())
    app.extensions[EXTENSION_KEY].cache.refresh()
    client = app.test_client()
    assert parse(client.get("/")).link("canonical") == ["https://example.org/"]
    assert "Sitemap: https://example.org/sitemap.xml" in client.get("/robots.txt").get_data(as_text=True)
    assert "<loc>https://example.org/methodology</loc>" in client.get("/sitemap.xml").get_data(as_text=True)


def test_loading_page_is_not_noindexed(make_app):
    # A 503 tells crawlers to come back; a noindex there could drop the homepage.
    resp = make_app(refresh=False).test_client().get("/")
    head = parse(resp)
    assert resp.status_code == 503
    assert "noindex" not in " ".join(head.content("name", "robots"))
    assert head.link("canonical") == [f"{SITE}/"]


@pytest.mark.parametrize("path", ["/", "/methodology", "/changelog"])
def test_every_local_head_reference_exists(make_app, path):
    """Icons, manifest and stylesheet links must not 404 (they all did before)."""
    client = make_app().test_client()
    head = parse(client.get(path))
    refs = [l["href"] for l in head.links if l.get("rel") != "canonical"] + head.scripts
    local = [r for r in refs if r.startswith("/")]
    assert local, "expected local icon/manifest/css links"
    for ref in local:
        assert client.get(ref).status_code == 200, ref
    for icon in client.get("/manifest.json").get_json()["icons"]:
        assert client.get(icon["src"]).status_code == 200, icon["src"]


# --- other pages ------------------------------------------------------------------

def test_methodology_page(make_app):
    resp = make_app().test_client().get("/methodology")
    body = resp.get_data(as_text=True)
    head = parse(resp)
    assert resp.status_code == 200
    assert head.link("canonical") == [f"{SITE}/methodology"]
    assert head.h1 == 1
    # Targets come from the condition definitions, current values from the data.
    for text in ("under 45%", "over 0.07", "at least 75%", "over 60%", "over 65", "62.5%", 'id="changes"'):
        assert text in body, text
    assert "not alt season" in body and "1 of 5 signals on" in body


def test_methodology_renders_before_data(make_app):
    resp = make_app(refresh=False).test_client().get("/methodology")
    assert resp.status_code == 200
    assert "still loading" in resp.get_data(as_text=True)


def test_changelog_head(make_app):
    head = parse(make_app().test_client().get("/changelog"))
    assert head.title == "Changelog | The Alt Signal"
    assert head.link("canonical") == [f"{SITE}/changelog"]


def test_unknown_page_is_404_and_noindex(make_app):
    resp = make_app().test_client().get("/no-such-page")
    head = parse(resp)
    assert resp.status_code == 404
    assert head.content("name", "robots") == ["noindex"]
    assert head.link("canonical") == []


# --- crawler files -----------------------------------------------------------------

def test_sitemap_lists_pages_only(make_app):
    app = make_app()
    root = ET.fromstring(app.test_client().get("/sitemap.xml").get_data())
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = {u.find("s:loc", ns).text: getattr(u.find("s:lastmod", ns), "text", None)
            for u in root.findall("s:url", ns)}
    assert set(urls) == {f"{SITE}/", f"{SITE}/methodology", f"{SITE}/changelog"}
    refreshed = app.extensions[EXTENSION_KEY].cache.snapshot().refreshed_at
    assert urls[f"{SITE}/"] == refreshed.isoformat(timespec="seconds").replace("+00:00", "Z")


def test_robots_txt(make_app):
    body = make_app().test_client().get("/robots.txt").get_data(as_text=True)
    assert body == f"User-agent: *\nAllow: /\n\nSitemap: {SITE}/sitemap.xml\n"


@pytest.mark.parametrize("path", ["/status", "/healthz"])
def test_monitoring_json_is_noindex(make_app, path):
    assert make_app().test_client().get(path).headers["X-Robots-Tag"] == "noindex"


# --- share image -------------------------------------------------------------------

def test_share_image(make_app):
    client = make_app().test_client()
    first = client.get("/og-image.png")
    image = Image.open(io.BytesIO(first.get_data()))
    assert image.format == "PNG" and image.size == (1200, 630)
    assert "max-age" in first.headers["Cache-Control"]
    assert client.get("/og-image.png?v=1").get_data() == first.get_data()  # rendered once per refresh


def test_share_image_before_data(make_app):
    resp = make_app(refresh=False).test_client().get("/og-image.png")
    assert resp.status_code == 200
    assert Image.open(io.BytesIO(resp.get_data())).size == (1200, 630)


# --- wording -------------------------------------------------------------------------

def test_description_skips_missing_values_and_fits():
    rows = [{"met": False}] * 5
    meta = home_page({"btc_dominance": None, "eth_btc": 0.05, "alt_breadth": None, "fear_greed": 20},
                     rows, False, datetime(2026, 1, 5, tzinfo=timezone.utc), "twice a day")
    assert meta.description == "Not alt season: 0 of 5 signals met on 5 Jan 2026. ETH/BTC 0.0500, Fear & Greed 20."
    long = home_page({"btc_dominance": 44.44, "eth_btc": 0.0712, "alt_breadth": 100.0, "fear_greed": 100},
                     [{"met": True}] * 5, True, datetime(2026, 12, 25, tzinfo=timezone.utc), "twice a day")
    assert long.description.startswith("Alt season: 5 of 5 signals met on 25 Dec 2026.")
    assert len(long.description) <= DESCRIPTION_LIMIT


@pytest.mark.parametrize("hours,text", [((14,), "once a day"), ((14, 22), "twice a day"),
                                        ((0, 8, 16), "3 times a day"), (tuple(range(24)), "every hour")])
def test_update_frequency(hours, text):
    assert update_frequency(hours) == text


def test_logo_on_every_page_and_share_image(make_app):
    client = make_app().test_client()
    for path in ("/", "/methodology", "/changelog", "/nope"):
        body = client.get(path).get_data(as_text=True)
        assert body.count('id="mark"') == 1, path          # drawn once in the header
        assert body.count('<use href="#mark"/>') == 1, path  # and reused in the footer
        assert "--mark-left: #ff7d47" in body, path
    purposes = {icon["purpose"] for icon in client.get("/manifest.json").get_json()["icons"]}
    assert purposes == {"any", "maskable"}


@pytest.mark.parametrize("met, left_side", [(0, (255, 125, 71)), (5, (246, 197, 46))])
def test_share_image_shows_the_logo(met, left_side):
    png = og_image.render(met, met == 5, "Tally.", None, datetime(2026, 12, 28, tzinfo=timezone.utc), "example.com")
    colors = Image.open(io.BytesIO(png)).convert("RGB").crop((1060, 20, 1140, 120)).getcolors(10000)
    assert left_side in {color for count, color in colors if count > 50}
