"""
Raw market data from CoinGecko and alternative.me.

Each source returns a small JSON-serialisable value, or None when it could
not be fetched (the cache then keeps that source's previous value). The
indicators themselves are derived from these in app/indicators.py.

A full refresh costs 7 CoinGecko calls (it was ~75 when volume was summed
over every listed coin).
"""

from __future__ import annotations

import logging

import requests

from .coingecko import CoinGeckoClient
from .indicators import price_change_over, wilder_rsi

logger = logging.getLogger(__name__)

# Coins ranked by market cap that the indicators look at: the top 50
# altcoins for breadth and the top 250 coins for volume share. Below that,
# CoinGecko's reported volume is dominated by thinly traded and wash-traded
# tokens.
TOP_COINS = 250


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
        data = self.client.get("global")
        try:
            market = data["data"]
            return {
                "total_market_cap_usd": float(market["total_market_cap"]["usd"]),
                "btc_dominance_pct": float(market["market_cap_percentage"]["btc"]),
            }
        except (TypeError, KeyError, ValueError):
            return None

    def eth_btc(self):
        data = self.client.get("simple/price", {"ids": "ethereum", "vs_currencies": "btc"})
        try:
            return float(data["ethereum"]["btc"])
        except (TypeError, KeyError, ValueError):
            return None

    def btc_history(self):
        """Daily RSI(14) and 30-day return, both from one year of daily closes."""
        data = self.client.get("coins/bitcoin/market_chart", {
            "vs_currency": "usd", "days": "365", "interval": "daily",
        })
        try:
            prices = [(int(t), float(p)) for t, p in data["prices"]]
        except (TypeError, KeyError, ValueError):
            return None
        rsi = wilder_rsi([p for _, p in prices])
        roi = price_change_over(prices, days=30)
        if rsi is None and roi is None:
            return None
        return {"rsi_14d": rsi, "roi_30d": roi}

    def top_coins(self):
        data = self.client.get("coins/markets", {
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": TOP_COINS,
            "page": 1,
            "price_change_percentage": "30d",
        })
        if not isinstance(data, list):
            return None
        coins = [{
            "id": c.get("id"),
            "symbol": (c.get("symbol") or "").upper(),
            "name": c.get("name"),
            "market_cap": c.get("market_cap"),
            "total_volume": c.get("total_volume"),
            # USD change. CoinGecko returns the USD figure here even when
            # vs_currency=btc, so performance vs BTC is computed explicitly.
            "change_30d": c.get("price_change_percentage_30d_in_currency"),
        } for c in data if c.get("id")]
        if not any(c["id"] == "bitcoin" for c in coins):
            return None
        return coins

    def pegged_assets(self):
        """
        Stablecoins and tokenized real-world assets (gold, treasuries, funds,
        loans). They sit in CoinGecko's market totals but are not altcoins, so
        they are left out of dominance, breadth and volume.
        """
        ids: set[str] = set()
        caps: dict[str, float] = {}
        stable_cap = tokenized_cap = 0.0
        for category, max_pages in (("stablecoins", 5), ("tokenized-products", 1)):
            for page in range(1, max_pages + 1):
                data = self.client.get("coins/markets", {
                    "vs_currency": "usd", "category": category, "per_page": 250,
                    "page": page, "order": "market_cap_desc",
                })
                if not isinstance(data, list):
                    return None  # an incomplete list would skew every share
                for coin in data:
                    coin_id = coin.get("id")
                    if not coin_id:
                        continue
                    ids.add(coin_id)
                    # Only ranked coins count toward CoinGecko's global total.
                    if coin.get("market_cap_rank") and coin_id not in caps:
                        cap = float(coin.get("market_cap") or 0)
                        caps[coin_id] = cap
                        if category == "stablecoins":
                            stable_cap += cap
                        else:
                            tokenized_cap += cap
                if len(data) < 250:
                    break
        if not ids:
            return None
        return {
            "ids": sorted(ids),
            "market_cap_usd": sum(caps.values()),
            "stablecoin_market_cap_usd": stable_cap,
            "tokenized_market_cap_usd": tokenized_cap,
        }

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
