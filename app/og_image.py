"""
The 1200x630 image shown when a link to the site is shared (X, Telegram,
Discord, Slack...). Drawn with Pillow from the current verdict, so a shared
link shows today's reading. One image per data refresh, kept in memory.
"""

from __future__ import annotations

import io
import os
import threading
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1200, 630
PAD_X, PAD_Y = 72, 64

BACKGROUND = "#111827"
TEXT = "#F9FAFB"
MUTED = "#9CA3AF"
TRACK = "#374151"
RULE = "#1F2937"
MET = "#22C55E"

SHORT_LABELS = {
    "btc_dominance": "BTC dominance",
    "eth_btc": "ETH/BTC",
    "alt_breadth": "Alts beating BTC",
    "alt_volume_share": "Alt volume share",
    "fear_greed": "Fear & Greed",
}

_HERE = os.path.dirname(__file__)
_FONTS = os.path.join(_HERE, "assets", "fonts")
_ICON = os.path.join(_HERE, "static", "images", "icon-192.png")


def _font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(os.path.join(_FONTS, f"Inter-{weight}.ttf"), size)


def _fit(draw: ImageDraw.ImageDraw, text: str, weight: str, size: int, max_width: int) -> ImageFont.FreeTypeFont:
    """Largest font up to `size` that keeps `text` within `max_width`."""
    font = _font(weight, size)
    while size > 20 and draw.textlength(text, font=font) > max_width:
        size -= 4
        font = _font(weight, size)
    return font


def _icon(size: int) -> Image.Image:
    icon = Image.open(_ICON).convert("RGBA").resize((size, size), Image.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=size // 5, fill=255)
    icon.putalpha(mask)
    return icon


def render(rows: list[dict] | None, is_alt_season: bool, refreshed_at: datetime | None,
           host: str, frequency: str) -> bytes:
    """PNG bytes. rows=None draws the generic card (no data yet)."""
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    right = WIDTH - PAD_X

    # Brand row
    icon_size = 48
    image.paste(_icon(icon_size), (PAD_X, PAD_Y), _icon(icon_size))
    draw.text((PAD_X + icon_size + 16, PAD_Y + icon_size // 2), "The Alt Signal",
              font=_font("Bold", 30), fill=TEXT, anchor="lm")
    if refreshed_at is not None:
        stamp = f"{refreshed_at.day} {refreshed_at:%b %Y} · {refreshed_at:%H:%M} UTC"
        draw.text((right, PAD_Y + icon_size // 2), stamp, font=_font("Regular", 24), fill=MUTED, anchor="rm")

    # Verdict
    baseline = 262
    if rows:
        met = sum(1 for row in rows if row["met"])
        score_font = _font("Bold", 64)
        score = f"{met} / {len(rows)}"
        draw.text((right, baseline - 30), score, font=score_font, fill=TEXT, anchor="rs")
        draw.text((right, baseline + 4), "signals met", font=_font("Regular", 24), fill=MUTED, anchor="rs")
        score_width = int(draw.textlength(score, font=score_font))
        headline = f"{'Alt season' if is_alt_season else 'Not alt season'}."
        font = _fit(draw, headline, "Bold", 104, right - PAD_X - score_width - 48)
    else:
        headline = "Is it alt season?"
        font = _fit(draw, headline, "Bold", 104, right - PAD_X)
    draw.text((PAD_X, baseline), headline, font=font, fill=MET if is_alt_season else TEXT, anchor="ls")

    # The five signals
    columns = rows or [{"key": key, "label": label, "display": "—", "met": None}
                       for key, label in SHORT_LABELS.items()]
    gap = 20
    col_width = (right - PAD_X - gap * (len(columns) - 1)) / len(columns)
    top = 352
    label_font, value_font = _font("Regular", 22), _font("Bold", 36)
    for i, row in enumerate(columns):
        x = round(PAD_X + i * (col_width + gap))
        met = row["met"] is True
        draw.rounded_rectangle((x, top, round(x + col_width), top + 12), radius=4, fill=MET if met else TRACK)
        label = SHORT_LABELS.get(row["key"], row["label"])
        draw.text((x, top + 52), label, font=label_font, fill=TEXT if met else MUTED, anchor="ls")
        draw.text((x, top + 100), row["display"], font=value_font, fill=MET if met else TEXT, anchor="ls")

    # Footer
    rule_y = HEIGHT - PAD_Y - 52
    draw.line((PAD_X, rule_y, right, rule_y), fill=RULE, width=2)
    footer_y = HEIGHT - PAD_Y - 8
    draw.text((PAD_X, footer_y), f"Five market signals, checked {frequency}.",
              font=_font("Regular", 24), fill=MUTED, anchor="ls")
    draw.text((right, footer_y), host, font=_font("Bold", 24), fill=TEXT, anchor="rs")

    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()


class ShareImageCache:
    """Renders at most once per data refresh; safe across request threads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key: object = None
        self._png: bytes | None = None

    def get(self, key: object, build) -> bytes:
        with self._lock:
            if self._png is None or key != self._key:
                self._png = build()
                self._key = key
            return self._png
