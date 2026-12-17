"""
Indicator fetchers. Each returns its value, or None when it could not be
computed (the cache then keeps the previous value). The calculations are
unchanged from the PythonAnywhere version.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone

import requests

from .coingecko import CoinGeckoClient

logger = logging.getLogger(__name__)


# --- pure calculations -------------------------------------------------------

def compute_rsi(prices: list[float], period: int = 14) -> float | None:
    """RSI using an EMA (k = 2 / (period + 1)) seeded with a simple average."""
    if len(prices) < period or any(p <= 0 for p in prices):
        return None
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains = [d if d > 0 else 0 for d in deltas]
    losses = [-d if d < 0 else 0 for d in deltas]
    if len(gains) < period:
        return None
    ema_gain = sum(gains[:period]) / period
    ema_loss = sum(losses[:period]) / period
    k = 2 / (period + 1)
    for i in range(period, len(gains)):
        ema_gain = gains[i] * k + ema_gain * (1 - k)
        ema_loss = losses[i] * k + ema_loss * (1 - k)
    if ema_loss == 0:
        return 100.0
    rs = ema_gain / ema_loss
    return round(100 - 100 / (1 + rs), 2)


def is_alt_season(values: dict) -> bool:
    fear_greed = values.get("fear_greed") or {}
    try:
        fear_greed_value = int(fear_greed.get("value", 0))
    except (TypeError, ValueError):
        fear_greed_value = 0
    return (
        values["bitcoin_dominance"] < 45
        and (values.get("eth_btc_ratio") or 0) > 0.07
        and fear_greed_value > 65
        and (values.get("btc_monthly_roi") or 0) < 0
        and (values.get("top10_alts_performance") or 0) > 10
        and (values.get("altcoin_volume_dominance") or 0) > 60
    )


# --- stablecoin list ---------------------------------------------------------

class StablecoinRegistry:
    """CoinGecko's stablecoin category, refetched at most once a day."""

    TTL = timedelta(hours=24)
    MAX_PAGES = 50

    def __init__(self, client: CoinGeckoClient, page_delay: float = 0.5):
        self.client = client
        self.page_delay = page_delay
        self._ids: set[str] | None = None
        self._fetched_at: datetime | None = None
        self._lock = threading.Lock()

    def get(self) -> set[str] | None:
        with self._lock:
            now = datetime.now(timezone.utc)
            if self._ids is None or now - self._fetched_at > self.TTL:
                fresh = self._fetch()
                if fresh:
                    self._ids, self._fetched_at = fresh, now
                elif self._ids is not None:
                    logger.warning("Stablecoin refresh failed; keeping the previous list")
            return self._ids

    def _fetch(self) -> set[str] | None:
        ids: set[str] = set()
        per_page = 250
        for page in range(1, self.MAX_PAGES + 1):
            data = self.client.get("coins/markets", {
                "vs_currency": "usd",
                "category": "stablecoins",
                "per_page": per_page,
                "page": page,
                "order": "market_cap_desc",
            })
            if data is None:
                return None  # a failed page means an incomplete list
            ids.update(coin["id"] for coin in data if "id" in coin)
            if len(data) < per_page:
                break
            time.sleep(self.page_delay)
        return ids or None


# --- fetchers ----------------------------------------------------------------

class IndicatorFetchers:
    def __init__(self, client: CoinGeckoClient, fear_greed_url: str, timeout: float = 10,
                 page_delay: float = 0.5, session: requests.Session | None = None):
        self.client = client
        self.fear_greed_url = fear_greed_url
        self.timeout = timeout
        self.page_delay = page_delay
        self.session = session or requests.Session()
        self.stablecoins = StablecoinRegistry(client, page_delay)

    def as_dict(self):
        """Fetchers in refresh order, keyed by the cache key they fill."""
        return {
            "market_data": self.market_data,
            "eth_btc_ratio": self.eth_btc_ratio,
            "bitcoin_rsi": self.bitcoin_rsi,
            "btc_monthly_roi": self.btc_monthly_roi,
            "top10_alts_performance": self.top10_alts_performance,
            "altcoin_volume_dominance": self.altcoin_volume_dominance,
            "fear_greed": self.fear_greed,
        }

    def market_data(self):
        data = self.client.get("global")
        if not data or "data" not in data:
            return None
        market = data["data"]
        try:
            return {
                "market_cap_percentage": {"btc": float(market["market_cap_percentage"]["btc"])},
                "total_market_cap": {"usd": float(market["total_market_cap"]["usd"])},
            }
        except (KeyError, TypeError, ValueError):
            return None

    def eth_btc_ratio(self):
        data = self.client.get("simple/price", {"ids": "ethereum,bitcoin", "vs_currencies": "usd"})
        try:
            return data["ethereum"]["usd"] / data["bitcoin"]["usd"]
        except (TypeError, KeyError, ZeroDivisionError):
            return None

    def bitcoin_rsi(self):
        data = self.client.get("coins/bitcoin/ohlc", {"vs_currency": "usd", "days": "14"})
        if not data:
            return None
        try:
            prices = [float(candle[4]) for candle in data]
        except (TypeError, IndexError, ValueError):
            return None
        return compute_rsi(prices)

    def btc_monthly_roi(self):
        data = self.client.get("coins/bitcoin/market_chart", {
            "vs_currency": "usd", "days": "30", "interval": "daily",
        })
        try:
            start, end = data["prices"][0][1], data["prices"][-1][1]
            return (end - start) / start * 100
        except (TypeError, KeyError, IndexError, ZeroDivisionError):
            return None

    def top10_alts_performance(self):
        stablecoins = self.stablecoins.get()
        if stablecoins is None:
            return None
        data = self.client.get("coins/markets", {
            "vs_currency": "btc",
            "order": "market_cap_desc",
            "per_page": "20",
            "sparkline": "false",
            "price_change_percentage": "30d",
        })
        if not data:
            return None
        alts = [c for c in data if c.get("id") != "bitcoin" and c.get("id") not in stablecoins][:10]
        changes = [c.get("price_change_percentage_30d_in_currency") for c in alts]
        changes = [c for c in changes if c is not None]
        if not changes:
            return None
        return sum(changes) / len(changes)

    def altcoin_volume_dominance(self):
        """24h volume share of altcoins vs BTC + altcoins, stablecoins excluded."""
        stablecoins = self.stablecoins.get()
        if stablecoins is None:
            return None
        bitcoin_volume = altcoin_volume = 0.0
        per_page = 250
        for page in range(1, 101):
            data = self.client.get("coins/markets", {
                "vs_currency": "usd",
                "per_page": per_page,
                "page": page,
                "price_change_percentage": "24h",
                "order": "market_cap_desc",
            })
            if data is None:
                return None  # a failed page would skew the share; keep the last value
            if not data:
                break
            for coin in data:
                volume = coin.get("total_volume")
                if not volume:
                    continue
                coin_id = coin.get("id", "")
                if coin_id == "bitcoin":
                    bitcoin_volume = float(volume)
                elif coin_id not in stablecoins:
                    altcoin_volume += float(volume)
            if len(data) < per_page:
                break
            time.sleep(self.page_delay)
        total = bitcoin_volume + altcoin_volume
        if bitcoin_volume <= 0 or total <= 0:
            return None
        dominance = altcoin_volume / total * 100
        return round(dominance, 2) if 0 <= dominance <= 100 else None

    def fear_greed(self):
        try:
            response = self.session.get(self.fear_greed_url, timeout=self.timeout)
            response.raise_for_status()
            entry = response.json()["data"][0]
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Fear & Greed fetch failed: %s", exc.__class__.__name__)
            return None
        return {
            "value": str(entry.get("value", "0")),
            "value_classification": entry.get("value_classification", "Unknown"),
        }
