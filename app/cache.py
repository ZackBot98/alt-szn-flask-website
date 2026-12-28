"""
In-memory market data, refreshed as a whole by the background scheduler.

Readers always get a complete, immutable snapshot: a refresh builds a new one
and swaps it in, so pages never see a half-refreshed or cleared cache. A key
whose fetch fails keeps its previous value. The last snapshot is written to
disk so a restarted worker can serve it straight away.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

logger = logging.getLogger(__name__)


# Bump when the shape of `data` changes, so an old snapshot on disk is not
# served as if it were current.
SNAPSHOT_VERSION = 3


@dataclass(frozen=True)
class Snapshot:
    data: dict = field(default_factory=dict)
    refreshed_at: datetime | None = None
    failed_keys: tuple[str, ...] = ()
    # When each source last fetched successfully.
    updated_at: dict = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return bool(self.data.get("top_coins"))

    @property
    def changed_at(self) -> datetime | None:
        """When any figure last changed: later than refreshed_at once a failed source has been retried."""
        return max(self.updated_at.values(), default=self.refreshed_at)

    def stale_sources(self, now: datetime, max_age_hours: float) -> set[str]:
        return {key for key, at in self.updated_at.items()
                if (now - at).total_seconds() > max_age_hours * 3600}


class MarketDataCache:
    def __init__(self, fetchers: dict[str, Callable[[], object]], snapshot_path: str | None = None):
        self.fetchers = fetchers
        self.snapshot_path = snapshot_path
        self._snapshot = Snapshot()
        self._refresh_lock = threading.Lock()
        self.last_attempt_at: datetime | None = None
        self.last_attempt_ok: bool | None = None

    @property
    def refreshing(self) -> bool:
        return self._refresh_lock.locked()

    def snapshot(self) -> Snapshot:
        return self._snapshot

    def refresh(self, retry_failed: bool = False) -> Snapshot:
        """
        Fetch every source and swap in the result. One refresh at a time.

        retry_failed fetches only what the last refresh missed. It keeps that
        refresh's time, because most of the figures still date from then.
        """
        if not self._refresh_lock.acquire(blocking=False):
            logger.info("Refresh already running; skipping")
            return self._snapshot
        try:
            started = datetime.now(timezone.utc)
            self.last_attempt_at = started
            logger.info("Refreshing market data")
            previous = self._snapshot
            data = dict(previous.data)
            updated_at = dict(previous.updated_at)
            failed = []
            keys = [k for k in self.fetchers if not retry_failed or k in previous.failed_keys]
            for key in keys:
                fetch = self.fetchers[key]
                try:
                    value = fetch()
                except Exception:
                    logger.exception("Fetcher %s raised", key)
                    value = None
                if value is None:
                    failed.append(key)
                else:
                    data[key] = value
                    updated_at[key] = datetime.now(timezone.utc)

            if len(failed) == len(keys):
                self.last_attempt_ok = False
                logger.error("Refresh got no data; keeping the previous snapshot")
                return previous

            finished = datetime.now(timezone.utc)
            self._snapshot = Snapshot(data=data, refreshed_at=previous.refreshed_at if retry_failed else finished,
                                      failed_keys=tuple(failed), updated_at=updated_at)
            self.last_attempt_ok = True
            elapsed = (finished - started).total_seconds()
            if failed:
                logger.warning("Refresh finished in %.0fs; kept previous values for: %s",
                               elapsed, ", ".join(failed))
            else:
                logger.info("Refresh finished in %.0fs", elapsed)
            self._persist()
            return self._snapshot
        finally:
            self._refresh_lock.release()

    # --- persistence ---------------------------------------------------------

    def load_snapshot(self) -> bool:
        if not self.snapshot_path or not os.path.exists(self.snapshot_path):
            return False
        try:
            with open(self.snapshot_path, encoding="utf-8") as fh:
                raw = json.load(fh)
            if raw.get("version") != SNAPSHOT_VERSION:
                logger.info("Ignoring cache snapshot from an older version")
                return False
            snapshot = Snapshot(
                data=dict(raw["data"]),
                refreshed_at=datetime.fromisoformat(raw["refreshed_at"]),
                failed_keys=tuple(raw.get("failed_keys", ())),
                updated_at={k: datetime.fromisoformat(v) for k, v in raw["updated_at"].items()},
            )
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Ignoring unreadable cache snapshot at %s", self.snapshot_path)
            return False
        self._snapshot = snapshot
        logger.info("Loaded cached data from %s", snapshot.refreshed_at.isoformat())
        return True

    def _persist(self) -> None:
        if not self.snapshot_path:
            return
        snap = self._snapshot
        payload = {
            "version": SNAPSHOT_VERSION,
            "updated_at": {k: v.isoformat() for k, v in snap.updated_at.items()},
            "data": snap.data,
            "refreshed_at": snap.refreshed_at.isoformat(),
            "failed_keys": list(snap.failed_keys),
        }
        tmp_path = f"{self.snapshot_path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp_path, self.snapshot_path)
        except OSError:
            logger.warning("Could not write cache snapshot to %s", self.snapshot_path)
