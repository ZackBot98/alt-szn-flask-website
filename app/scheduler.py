"""
Background refresher: pulls data at the scheduled UTC hours.

On PythonAnywhere the refresh ran inside whichever page request landed in a
pull hour, so it was skipped when nobody visited and blocked the visitor for
minutes when someone did. Here a daemon thread does it on time, off the
request path.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone

from .cache import MarketDataCache

logger = logging.getLogger(__name__)


def next_pull_time(now: datetime, pull_hours: tuple[int, ...]) -> datetime:
    """First scheduled pull strictly after `now`."""
    for hour in sorted(pull_hours):
        candidate = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        if candidate > now:
            return candidate
    tomorrow = now + timedelta(days=1)
    return tomorrow.replace(hour=min(pull_hours), minute=0, second=0, microsecond=0)


def previous_pull_time(now: datetime, pull_hours: tuple[int, ...]) -> datetime:
    """Most recent scheduled pull at or before `now`."""
    for hour in sorted(pull_hours, reverse=True):
        candidate = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        if candidate <= now:
            return candidate
    yesterday = now - timedelta(days=1)
    return yesterday.replace(hour=max(pull_hours), minute=0, second=0, microsecond=0)


def refresh_due(refreshed_at: datetime | None, now: datetime, pull_hours: tuple[int, ...]) -> bool:
    """True when there is no data or the last scheduled pull was missed."""
    return refreshed_at is None or refreshed_at < previous_pull_time(now, pull_hours)


class RefreshScheduler:
    def __init__(self, cache: MarketDataCache, pull_hours: tuple[int, ...], retry_minutes: int = 15):
        self.cache = cache
        self.pull_hours = pull_hours
        self.retry = timedelta(minutes=retry_minutes)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="market-data-refresh", daemon=True)
        self._thread.start()
        logger.info("Refresh scheduler started; pulls at %s UTC",
                    ", ".join(f"{h:02d}:00" for h in self.pull_hours))

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                wait = self._tick(datetime.now(timezone.utc))
            except Exception:
                logger.exception("Refresh scheduler tick failed")
                wait = self.retry
            self._stop.wait(max(wait.total_seconds(), 1))

    def _tick(self, now: datetime) -> timedelta:
        """Refresh if due; return how long to sleep before the next check."""
        if refresh_due(self.cache.snapshot().refreshed_at, now, self.pull_hours):
            self.cache.refresh()
            now = datetime.now(timezone.utc)
            if refresh_due(self.cache.snapshot().refreshed_at, now, self.pull_hours):
                until_next = next_pull_time(now, self.pull_hours) - now
                return min(self.retry, until_next + timedelta(seconds=5))
        until_next = next_pull_time(now, self.pull_hours) - now
        return until_next + timedelta(seconds=5)
