"""
Raw market data from CoinGecko and alternative.me.

Each source returns a small JSON-serialisable value, or None when it could
not be fetched (the cache then keeps that source's previous value). The
indicators themselves are derived from these in app/indicators.py.

A full refresh costs 10 CoinGecko calls (it was ~75 when volume was summed
over every listed coin).
"""

from __future__ import annotations

import logging

import requests

from .coingecko import CoinGeckoClient
from .indicators import wilder_rsi

logger = logging.getLogger(__name__)

# Market caps are added up over the 1,000 largest coins (4 pages of 250).
# Everything below that is worth less than 1% of the altcoin total.
COIN_PAGES = 4
PAGE_SIZE = 250


class MarketSources:
    def __init__(self, client: CoinGeckoClient, fear_greed_url: str, timeout: float = 10,
                 session: requests.Session | None = None):
        self.client = client
        self.fear_greed_url = fear_greed_url
        self.timeout = timeout
        self.session = session or requests.Session()

    def as_dict(self):
        """Sources in refresh order, keyed by the cache key they fill."""
        return {
            "global": self.global_market,
            "eth_btc": self.eth_btc,
            "btc_history": self.btc_history,
            "top_coins": self.top_coins,
            "pegged": self.pegged_assets,
            "fear_greed": self.fear_greed,
        }

    def global_market(self):
        """
        Bitcoin dominance as CoinGecko publishes it, shown for comparison only.

        CoinGecko's market total is not used: in December 2026 it was $60-90B
        smaller than the sum of its own coins and drifted by $30B within hours,
        which put 2 to 4 points on Bitcoin dominance.
        """
        data = self.client.get("global")
        try:
            return {"btc_dominance_pct": float(data["data"]["market_cap_percentage"]["btc"])}
        except (TypeError, KeyError, ValueError):
            return None

    def eth_btc(self):
        data = self.client.get("simple/price", {"ids": "ethereum", "vs_currencies": "btc"})
        try:
            return float(data["ethereum"]["btc"])
        except (TypeError, KeyError, ValueError):
            return None

    def btc_history(self):
        """Daily RSI(14) from one year of daily closes."""
        data = self.client.get("coins/bitcoin/market_chart", {
            "vs_currency": "usd", "days": "365", "interval": "daily",
        })
        try:
            rsi = wilder_rsi([float(p) for _, p in data["prices"]])
        except (TypeError, KeyError, ValueError):
            return None
        return None if rsi is None else {"rsi_14d": rsi}

    def top_coins(self):
        """The largest coins by market cap, largest first."""
        coins: dict[str, dict] = {}
        for page in range(1, COIN_PAGES + 1):
            data = self.client.get("coins/markets", {
                "vs_currency": "usd",
                "order": "market_cap_desc",
                "per_page": PAGE_SIZE,
                "page": page,
                "price_change_percentage": "30d",
            })
            if not isinstance(data, list):
                return None  # a missing page would skew every share
            for c in data:
                # A coin that changes rank between two calls can be on both pages.
                if c.get("id") and c["id"] not in coins:
                    coins[c["id"]] = {
                        "id": c["id"],
                        "symbol": (c.get("symbol") or "").upper(),
                        "name": c.get("name"),
                        "market_cap": c.get("market_cap"),
                        "total_volume": c.get("total_volume"),
                        # USD change. CoinGecko returns the USD figure here even when
                        # vs_currency=btc, so performance vs BTC is computed explicitly.
                        "change_30d": c.get("price_change_percentage_30d_in_currency"),
                    }
            if len(data) < PAGE_SIZE:
                break
        if "bitcoin" not in coins:
            return None
        return list(coins.values())

    def pegged_assets(self):
        """
        Ids of stablecoins and tokenized real-world assets (gold, treasuries,
        funds, loans). They are listed among the coins but are not altcoins, so
        they are left out of dominance, breadth and volume.
        """
        ids: set[str] = set()
        for category, max_pages in (("stablecoins", 5), ("tokenized-products", 1)):
            for page in range(1, max_pages + 1):
                data = self.client.get("coins/markets", {
                    "vs_currency": "usd", "category": category, "per_page": PAGE_SIZE,
                    "page": page, "order": "market_cap_desc",
                })
                if not isinstance(data, list):
                    return None  # an incomplete list would skew every share
                ids.update(coin["id"] for coin in data if coin.get("id"))
                if len(data) < PAGE_SIZE:
                    break
        return {"ids": sorted(ids)} if ids else None

    def fear_greed(self):
        try:
            response = self.session.get(self.fear_greed_url, timeout=self.timeout)
            response.raise_for_status()
            entry = response.json()["data"][0]
            value = int(entry["value"])
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Fear & Greed fetch failed: %s", exc.__class__.__name__)
            return None
        return {"value": value, "classification": entry.get("value_classification", "")}
