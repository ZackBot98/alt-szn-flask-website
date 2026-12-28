"""
Settings, read from the environment once at startup.

On Render these come from the service's Environment tab (render.yaml lists
them); locally from a .env file (see .env.example).
"""

import os


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    return int(raw) if raw else default


def _env_hours(name: str, default: str) -> tuple[int, ...]:
    raw = (os.getenv(name) or default).strip()
    hours = sorted({int(part) for part in raw.split(",") if part.strip()})
    if not hours or any(h < 0 or h > 23 for h in hours):
        raise ValueError(f"{name} must be comma-separated UTC hours 0-23, got {raw!r}")
    return tuple(hours)


def _max_gap_hours(hours: tuple[int, ...]) -> int:
    """Longest wait between consecutive scheduled pulls, wrapping past midnight."""
    ordered = sorted(hours)
    gaps = [b - a for a, b in zip(ordered, ordered[1:])] + [ordered[0] + 24 - ordered[-1]]
    return max(gaps)


def load_config() -> dict:
    pull_times = _env_hours("PULL_TIMES_UTC", "14,22")
    return {
        "COINGECKO_API_URL": "https://api.coingecko.com/api/v3/",
        "FEAR_GREED_API": "https://api.alternative.me/fng/",
        "COINGECKO_API_KEY": (os.getenv("COINGECKO_API_KEY") or "").strip() or None,
        "GOOGLE_ANALYTICS_ID": (os.getenv("GOOGLE_ANALYTICS_ID") or "").strip() or None,
        # Public address of the site, used for canonical links, the sitemap and
        # share previews. Search engines and social sites only see this host.
        "SITE_URL": (os.getenv("SITE_URL") or "https://www.thealtsignal.com").strip().rstrip("/"),
        # Scheduled pulls (UTC hours). A refresh costs 10 CoinGecko calls, so even
        # hourly pulls (~7,200 calls/month) fit the Demo plan.
        "PULL_TIMES_UTC": pull_times,
        # Data is stale once it is older than the longest gap between pulls
        # plus an hour's grace (17h for 14:00/22:00: the 22:00 data is
        # legitimately 16 hours old just before the 14:00 pull).
        "STALE_AFTER_HOURS": _max_gap_hours(pull_times) + 1,
        # CoinGecko Demo plan: 30 calls/minute, 10,000 calls/month.
        "MAX_REQUESTS_PER_MINUTE": _env_int("COINGECKO_MAX_PER_MINUTE", 30),
        "MAX_MONTHLY_API_CALLS": _env_int("COINGECKO_MONTHLY_LIMIT", 10000),
        "SAFETY_MARGIN": 0.8,
        "REQUEST_TIMEOUT_SECONDS": 10,
        # Minutes to wait before retrying a refresh that got no data at all.
        "REFRESH_RETRY_MINUTES": _env_int("REFRESH_RETRY_MINUTES", 15),
        # The last good data is written here so a restarted worker serves it
        # at once instead of spending another full refresh. Render's disk is
        # wiped on each deploy, so a deploy still starts with one refresh.
        "CACHE_SNAPSHOT_PATH": os.getenv("CACHE_SNAPSHOT_PATH", "/tmp/altsignal-cache.json"),
        "ENABLE_SCHEDULER": _env_bool("ENABLE_SCHEDULER", True),
        # Number of proxies in front of the app (1 on Render) so request
        # scheme/host/IP come from X-Forwarded-* headers.
        "TRUSTED_PROXY_COUNT": _env_int("TRUSTED_PROXY_COUNT", 0),
        "SEND_FILE_MAX_AGE_DEFAULT": 3600,
    }
