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

from .display import INK, SEASONS, logo_accent

WIDTH, HEIGHT = 1200, 630
PAD = 64
LINE_Y = 478          # the Bitcoin line
CHART_HEIGHT = 330    # tallest gain plus deepest loss

_ASSETS = os.path.join(os.path.dirname(__file__), "assets")
_FONTS = os.path.join(_ASSETS, "fonts")


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(os.path.join(_FONTS, f"{name}.ttf"), size)


def _display(size: int) -> ImageFont.FreeTypeFont:
    return _font("Besley-ExtraBold", size)


def _text(size: int) -> ImageFont.FreeTypeFont:
    return _font("LibreFranklin-Medium", size)


def _paste_mark(image: Image.Image, met: int, height: int, right: int, bottom: int) -> int:
    """Puts the logo with its bottom right corner at (right, bottom). Returns its left edge."""
    name = "mark.png" if logo_accent(met) == SEASONS[5] else "mark-yellow.png"
    with Image.open(os.path.join(_ASSETS, name)) as source:
        mark = source.convert("RGBA").resize((round(source.width * height / source.height), height), Image.LANCZOS)
    image.paste(mark, (right - mark.width, bottom - height), mark)
    return right - mark.width


def render(met: int, is_alt_season: bool, tally: str, skyline: dict | None,
           refreshed_at: datetime | None, host: str) -> bytes:
    """PNG bytes. refreshed_at=None draws the generic card (no data yet)."""
    field = SEASONS[met]
    image = Image.new("RGB", (WIDTH, HEIGHT), field)
    draw = ImageDraw.Draw(image)
    right = WIDTH - PAD
    under_text = 0.0  # tallest bar below the tally

    if skyline:
        # Leave room above the tallest bar and below the deepest one.
        height = min(CHART_HEIGHT, 100 / max(skyline["down"], 0.01), 340 / max(skyline["up"], 0.01))
        width = (right - PAD) / len(skyline["bars"])
        for i, bar in enumerate(skyline["bars"]):
            x0, x1 = PAD + i * width + 2, PAD + (i + 1) * width - 2
            size = bar["height"] * height
            if bar["beat"]:
                top = LINE_Y - size
                draw.rectangle((x0, top, x1, LINE_Y), fill=INK)
                if bar["cut"]:
                    draw.polygon(((x0, top + 20), (x1, top + 12), (x1, top + 18), (x0, top + 26)), fill=field)
                if x0 < PAD + draw.textlength(tally, font=_text(28)) + 20:
                    under_text = max(under_text, size)
            else:
                draw.rectangle((x0, LINE_Y, x1, LINE_Y + size), fill="#ffffff")
    draw.rectangle((0, LINE_Y - 2, WIDTH, LINE_Y + 1), fill=INK)

    draw.text((PAD, 74), "Is it alt season?", font=_text(34), fill=INK, anchor="ls")
    if refreshed_at is not None:
        answer = "Yes." if is_alt_season else "Not yet."
        # Smaller when the bars below it are tall (most coins far ahead of Bitcoin).
        size = 168 if LINE_Y - under_text > 350 else 112
        draw.text((PAD - 6, 74 + size), answer, font=_display(size), fill=INK, anchor="ls")
        # Clear of the "y" in "Not yet."
        draw.text((PAD, 74 + round(size * 1.27) + 44), tally, font=_text(28), fill=INK, anchor="ls")
        date = f"{refreshed_at.day} {refreshed_at:%B %Y}"
        draw.text((right, HEIGHT - 40), date, font=_text(26), fill=INK, anchor="rs")
    else:
        draw.text((PAD - 4, 190), "The Alt Signal", font=_display(112), fill=INK, anchor="ls")
        draw.text((PAD, 250), tally, font=_text(28), fill=INK, anchor="ls")
        # The logo stands on the line, which must not show through its bars.
        draw.rectangle((right - 165, LINE_Y - 2, right - 41, LINE_Y + 1), fill=field)
        _paste_mark(image, met, 300, right, LINE_Y + 40)
    if skyline or refreshed_at is not None:
        left = _paste_mark(image, met, 92, right, 116)
        draw.text((left - 18, 98), host, font=_display(28), fill=INK, anchor="rs")
    else:
        draw.text((PAD, HEIGHT - 40), host, font=_display(28), fill=INK, anchor="ls")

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
