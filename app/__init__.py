"""
Alt Season Indicators (thealtsignal.com).

create_app() builds the Flask app, the CoinGecko client and the market data
cache. The background refresher starts with the first request. Served on
Render by gunicorn (see render.yaml).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from dotenv import load_dotenv
from flask import Flask

from .cache import MarketDataCache
from .coingecko import CoinGeckoClient, RateLimiter, UsageTracker
from .config import load_config
from .scheduler import RefreshScheduler
from .sources import MarketSources

EXTENSION_KEY = "altsignal"


@dataclass
class MarketDataService:
    cache: MarketDataCache
    scheduler: RefreshScheduler
    usage: UsageTracker


def create_app(overrides: dict | None = None,
               fetchers: dict[str, Callable[[], object]] | None = None) -> Flask:
    load_dotenv()
    _configure_logging()

    app = Flask(__name__)
    app.config.update(load_config())
    if overrides:
        app.config.update(overrides)

    if app.config["TRUSTED_PROXY_COUNT"] > 0:
        from werkzeug.middleware.proxy_fix import ProxyFix

        n = app.config["TRUSTED_PROXY_COUNT"]
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=n, x_proto=n, x_host=n)

    usage = UsageTracker(app.config["MAX_MONTHLY_API_CALLS"], app.config["SAFETY_MARGIN"])
    if fetchers is None:
        client = CoinGeckoClient(
            base_url=app.config["COINGECKO_API_URL"],
            api_key=app.config["COINGECKO_API_KEY"],
            limiter=RateLimiter(app.config["MAX_REQUESTS_PER_MINUTE"]),
            usage=usage,
            timeout=app.config["REQUEST_TIMEOUT_SECONDS"],
        )
        if not app.config["COINGECKO_API_KEY"]:
            app.logger.warning("COINGECKO_API_KEY is not set; using CoinGecko's keyless limits")
        fetchers = MarketSources(
            client, app.config["FEAR_GREED_API"], timeout=app.config["REQUEST_TIMEOUT_SECONDS"],
        ).as_dict()

    cache = MarketDataCache(fetchers, app.config["CACHE_SNAPSHOT_PATH"])
    cache.load_snapshot()
    scheduler = RefreshScheduler(cache, app.config["PULL_TIMES_UTC"], app.config["REFRESH_RETRY_MINUTES"])
    app.extensions[EXTENSION_KEY] = MarketDataService(cache=cache, scheduler=scheduler, usage=usage)

    from .routes import register_routes

    register_routes(app)

    if app.config["ENABLE_SCHEDULER"]:
        # Started by the first request (on Render, the health check) and not here:
        # with gunicorn --preload this code runs in the parent process, and a thread
        # started there never reaches the worker that serves the pages.
        @app.before_request
        def ensure_refresher():
            scheduler.start()
    return app


def _configure_logging() -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
