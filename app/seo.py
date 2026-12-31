"""
What search engines and link previews see: page titles and descriptions,
structured data (JSON-LD), the sitemap and robots.txt.

Kept apart from the templates so the wording can be tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from xml.sax.saxutils import escape

SITE_NAME = "The Alt Signal"
SAME_AS = (
    "https://t.me/TheAltSignalAlerts",
    "https://www.tiktok.com/@thealtsignal1",
    "https://github.com/ZackBot98/alt-szn-flask-website",
    "https://buymeacoffee.com/thealtsignal",
)
# Change this when the methodology page's content changes (sitemap lastmod).
METHODOLOGY_UPDATED = "2026-12-28"
# Search results cut descriptions at roughly this many characters.
DESCRIPTION_LIMIT = 160


@dataclass(frozen=True)
class PageMeta:
    title: str
    description: str
    # Canonical path such as "/methodology". None: no canonical link (error pages).
    path: str | None
    # Title for link previews, when it should differ from the browser title.
    og_title: str | None = None
    robots: str | None = None


def update_frequency(pull_times: tuple[int, ...]) -> str:
    """'twice a day' for (14, 22); used wherever the update schedule is described."""
    n = len(pull_times)
    if n == 1:
        return "once a day"
    if n == 2:
        return "twice a day"
    if n == 24:
        return "every hour"
    return f"{n} times a day"


def verdict(is_alt_season: bool) -> str:
    return "Alt season" if is_alt_season else "Not alt season"


def short_date(moment: datetime) -> str:
    return f"{moment.day} {moment:%b %Y}"


def home_page(values: dict | None, rows: list[dict] | None, is_alt_season: bool,
              refreshed_at: datetime | None, frequency: str) -> PageMeta:
    title = f"Is It Alt Season? Altcoin Season Indicators | {SITE_NAME}"
    generic = (
        "Is it alt season? Five market signals (Bitcoin dominance, ETH/BTC, altcoin "
        f"breadth, altcoin volume share and Fear & Greed) checked {frequency}."
    )
    if not rows or refreshed_at is None or values is None:
        return PageMeta(title=title, description=generic, path="/")

    met = sum(1 for row in rows if row["met"])
    headline = f"{verdict(is_alt_season)}: {met} of {len(rows)} signals met"
    facts = []
    if values.get("btc_dominance") is not None:
        facts.append(f"BTC dominance {values['btc_dominance']:.1f}% (ex-stablecoins)")
    if values.get("eth_btc") is not None:
        facts.append(f"ETH/BTC {values['eth_btc']:.4f}")
    if values.get("alt_breadth") is not None:
        facts.append(f"{values['alt_breadth']:.0f}% of top alts beating BTC")
    if values.get("fear_greed") is not None:
        facts.append(f"Fear & Greed {values['fear_greed']}")

    lead = f"{headline} on {short_date(refreshed_at)}."
    description, included = lead, []
    for fact in facts:
        # Add facts in order while the text still fits in a search result.
        candidate = f"{lead} {', '.join(included + [fact])}."
        if len(candidate) > DESCRIPTION_LIMIT:
            break
        included.append(fact)
        description = candidate
    return PageMeta(title=title, description=description, path="/", og_title=headline)


def methodology_page() -> PageMeta:
    return PageMeta(
        title=f"How Alt Season Is Measured: The 5 Signals | {SITE_NAME}",
        description=(
            "The five signals behind The Alt Signal's alt season call: Bitcoin dominance, "
            "ETH/BTC, altcoin breadth, altcoin volume share and Fear & Greed, with "
            "targets, formulas and data sources."
        ),
        path="/methodology",
    )


def changelog_page() -> PageMeta:
    return PageMeta(
        title=f"Changelog | {SITE_NAME}",
        description="What has changed on The Alt Signal: new indicators, methodology fixes and site updates.",
        path="/changelog",
    )


def error_page(title: str = "Error") -> PageMeta:
    return PageMeta(title=f"{title} | {SITE_NAME}", description="", path=None, robots="noindex")


def json_ld(site_url: str, page: PageMeta, date_modified: datetime | None = None) -> dict:
    """WebSite + Organization (site name and logo in search results) + this page."""
    website = f"{site_url}/#website"
    organization = f"{site_url}/#organization"
    webpage = {
        "@type": "WebPage",
        "@id": f"{site_url}{page.path}#webpage",
        "url": f"{site_url}{page.path}",
        "name": page.title,
        "description": page.description,
        "isPartOf": {"@id": website},
        "publisher": {"@id": organization},
        "inLanguage": "en",
    }
    if date_modified is not None:
        webpage["dateModified"] = date_modified.isoformat(timespec="seconds").replace("+00:00", "Z")
    return {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "WebSite",
                "@id": website,
                "url": f"{site_url}/",
                "name": SITE_NAME,
                "alternateName": ["Alt Season Indicators", "thealtsignal.com"],
                "publisher": {"@id": organization},
                "inLanguage": "en",
            },
            {
                "@type": "Organization",
                "@id": organization,
                "name": SITE_NAME,
                "url": f"{site_url}/",
                "logo": f"{site_url}/static/images/icon-512.png",
                "sameAs": list(SAME_AS),
            },
            webpage,
        ],
    }


def sitemap_xml(site_url: str, entries: list[tuple[str, str | None]]) -> str:
    """entries: (path, lastmod as a W3C date or datetime string, or None)."""
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for path, lastmod in entries:
        lines.append("  <url>")
        lines.append(f"    <loc>{escape(site_url + path)}</loc>")
        if lastmod:
            lines.append(f"    <lastmod>{escape(lastmod)}</lastmod>")
        lines.append("  </url>")
    lines.append("</urlset>")
    return "\n".join(lines) + "\n"


def robots_txt(site_url: str) -> str:
    return f"User-agent: *\nAllow: /\n\nSitemap: {site_url}/sitemap.xml\n"
