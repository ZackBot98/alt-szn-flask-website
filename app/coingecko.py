"""
CoinGecko HTTP client: per-minute rate limit, monthly budget, 429 back-off.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

import requests

logger = logging.getLogger(__name__)


class RateLimiter:
    """Sliding one-minute window; blocks until a call is allowed."""

    def __init__(self, max_per_minute: int, clock=time.monotonic, sleep=time.sleep):
        self.max_per_minute = max_per_minute
        self._calls: list[float] = []
        self._lock = threading.Lock()
        self._clock = clock
        self._sleep = sleep

    def wait(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                self._calls = [t for t in self._calls if now - t < 60]
                if len(self._calls) < self.max_per_minute:
                    self._calls.append(now)
                    return
                wait_for = 60 - (now - self._calls[0])
            self._sleep(min(max(wait_for, 0.05), 1.0))


class UsageTracker:
    """Counts calls this calendar month (UTC) against a safety-margined budget."""

    def __init__(self, monthly_limit: int, safety_margin: float):
        self.max_allowed = int(monthly_limit * safety_margin)
        self._lock = threading.Lock()
        self.calls = 0
        self.month_start = self._month_start(datetime.now(timezone.utc))

    @staticmethod
    def _month_start(now: datetime) -> datetime:
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    def try_consume(self) -> bool:
        with self._lock:
            current = self._month_start(datetime.now(timezone.utc))
            if current != self.month_start:
                self.month_start = current
                self.calls = 0
            if self.calls >= self.max_allowed:
                return False
            self.calls += 1
            return True

    def stats(self) -> dict:
        with self._lock:
            calls = self.calls
            month_start = self.month_start
        now = datetime.now(timezone.utc)
        days_elapsed = (now - month_start).days + 1
        daily_average = calls / days_elapsed
        return {
            "calls_used": calls,
            "calls_remaining": max(self.max_allowed - calls, 0),
            "max_allowed": self.max_allowed,
            "month_start": month_start.strftime("%Y-%m-%d"),
            "usage_percentage": round(calls / self.max_allowed * 100, 1) if self.max_allowed else 100.0,
            "daily_average": round(daily_average, 1),
            "projected_monthly": round(daily_average * 30),
        }


class CoinGeckoClient:
    MAX_ATTEMPTS = 3

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        limiter: RateLimiter,
        usage: UsageTracker,
        timeout: float = 10,
        session: requests.Session | None = None,
        sleep=time.sleep,
    ):
        self.base_url = base_url
        self.limiter = limiter
        self.usage = usage
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers["accept"] = "application/json"
        if api_key:
            self.session.headers["x-cg-demo-api-key"] = api_key
        self._sleep = sleep

    def get(self, endpoint: str, params: dict | None = None):
        """Return the decoded JSON body, or None on any failure."""
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            if not self.usage.try_consume():
                logger.warning("CoinGecko monthly budget reached; skipping %s", endpoint)
                return None
            self.limiter.wait()
            try:
                response = self.session.get(self.base_url + endpoint, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                logger.warning("CoinGecko %s failed: %s", endpoint, exc.__class__.__name__)
                return None
            if response.status_code == 429 and attempt < self.MAX_ATTEMPTS:
                delay = _retry_after(response, default=30 * attempt)
                logger.warning("CoinGecko rate-limited on %s; retrying in %ss", endpoint, delay)
                self._sleep(delay)
                continue
            if not response.ok:
                logger.warning("CoinGecko %s returned HTTP %s", endpoint, response.status_code)
                return None
            try:
                return response.json()
            except ValueError:
                logger.warning("CoinGecko %s returned a non-JSON body", endpoint)
                return None
        return None


def _retry_after(response, default: int) -> int:
    try:
        return min(max(int(response.headers.get("Retry-After", default)), 1), 120)
    except (TypeError, ValueError):
        return default
