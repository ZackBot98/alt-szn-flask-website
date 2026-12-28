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
SNAPSHOT_VERSION = 2


@dataclass(frozen=True)
class Snapshot:
    data: dict = field(default_factory=dict)
    refreshed_at: datetime | None = None
    failed_keys: tuple[str, ...] = ()
    # When each source last fetched successfully.
    updated_at: dict = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return bool(self.data.get("global"))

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

    def refresh(self) -> Snapshot:
        """Fetch every indicator and swap in the result. One refresh at a time."""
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
            for key, fetch in self.fetchers.items():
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

            if len(failed) == len(self.fetchers):
                self.last_attempt_ok = False
                logger.error("Refresh got no data; keeping the previous snapshot")
                return previous

            self._snapshot = Snapshot(data=data, refreshed_at=datetime.now(timezone.utc),
                                      failed_keys=tuple(failed), updated_at=updated_at)
            self.last_attempt_ok = True
            elapsed = (self._snapshot.refreshed_at - started).total_seconds()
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
