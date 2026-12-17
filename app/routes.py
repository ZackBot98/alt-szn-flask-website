from __future__ import annotations

import os
from datetime import datetime, timezone

from flask import Flask, current_app, jsonify, render_template, send_from_directory

from .indicators import is_alt_season
from .scheduler import next_pull_time

TIME_FORMAT = "%Y-%m-%d %H:%M:%S UTC"


def _service():
    from . import EXTENSION_KEY

    return current_app.extensions[EXTENSION_KEY]


def _hours_since(moment: datetime | None, now: datetime) -> float | None:
    if moment is None:
        return None
    return round((now - moment).total_seconds() / 3600, 1)


def _health(service, now: datetime) -> tuple[str, dict]:
    snap = service.cache.snapshot()
    hours = _hours_since(snap.refreshed_at, now)
    usage = service.usage.stats()
    checks = {
        "api_connectivity": service.cache.last_attempt_ok is not False,
        "data_freshness": hours is not None and hours < current_app.config["STALE_AFTER_HOURS"],
        "cache_functionality": snap.ready,
        "rate_limit_status": usage["calls_remaining"] > 0,
    }
    passed = sum(checks.values())
    if passed == len(checks):
        status = "healthy"
    elif passed >= len(checks) * 0.75:
        status = "degraded"
    else:
        status = "unhealthy"
    return status, checks


def _version() -> str | None:
    return os.getenv("APP_VERSION") or (os.getenv("RENDER_GIT_COMMIT") or "")[:12] or None


def register_routes(app: Flask) -> None:
    static_dir = os.path.join(app.root_path, "static")

    @app.template_filter("number_format")
    def number_format_filter(value):
        return "{:,.2f}".format(float(value))

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return response

    @app.get("/")
    def index():
        service = _service()
        snap = service.cache.snapshot()
        ga_id = current_app.config["GOOGLE_ANALYTICS_ID"]
        if not snap.ready:
            message = "Market data is loading. Please refresh in a minute or two."
            response = current_app.make_response(
                (render_template("error.html", error=message, google_analytics_id=ga_id), 503)
            )
            response.headers["Retry-After"] = "60"
            return response

        data = snap.data
        market = data["market_data"]
        bitcoin_dominance = market["market_cap_percentage"]["btc"]
        total_market_cap = market["total_market_cap"]["usd"]
        altcoin_market_cap = total_market_cap - bitcoin_dominance * total_market_cap / 100
        altcoin_dominance_ratio = (100 - bitcoin_dominance) / 100
        fear_greed = data.get("fear_greed") or {"value": "0", "value_classification": "Unknown"}

        now = datetime.now(timezone.utc)
        next_pull = next_pull_time(now, current_app.config["PULL_TIMES_UTC"])
        minutes_until_pull = int((next_pull - now).total_seconds() / 60)
        cache_status = {
            "last_refresh": snap.refreshed_at.strftime(TIME_FORMAT),
            "next_scheduled_pull": next_pull.strftime("%Y-%m-%d %H:%M UTC"),
            # The template shows "Refreshing..." when this is 0.
            "minutes_until_refresh": 0 if service.cache.refreshing else max(minutes_until_pull, 1),
        }

        return render_template(
            "index.html",
            bitcoin_dominance=bitcoin_dominance or 0,
            altcoin_market_cap=altcoin_market_cap or 0,
            eth_btc_ratio=data.get("eth_btc_ratio") or 0,
            fear_greed=fear_greed,
            is_alt_season=is_alt_season({**data, "bitcoin_dominance": bitcoin_dominance}),
            bitcoin_rsi=data.get("bitcoin_rsi") or 0,
            altcoin_dominance_ratio=altcoin_dominance_ratio or 0,
            btc_monthly_roi=data.get("btc_monthly_roi") or 0,
            top10_alts_perf=data.get("top10_alts_performance") or 0,
            volume_dominance=data.get("altcoin_volume_dominance") or 0,
            last_updated=now.strftime(TIME_FORMAT),
            cache_status=cache_status,
            api_usage=service.usage.stats(),
            google_analytics_id=ga_id,
        )

    @app.get("/changelog")
    def changelog():
        return render_template("changelog.html", google_analytics_id=current_app.config["GOOGLE_ANALYTICS_ID"])

    @app.get("/favicon.ico")
    def favicon():
        return send_from_directory(os.path.join(static_dir, "images"), "icon.svg", mimetype="image/svg+xml")

    @app.get("/robots.txt")
    def robots():
        return send_from_directory(static_dir, "robots.txt", mimetype="text/plain")

    @app.get("/sitemap.xml")
    def sitemap():
        return send_from_directory(static_dir, "sitemap.xml", mimetype="application/xml")

    @app.get("/manifest.json")
    def manifest():
        return send_from_directory(static_dir, "manifest.json", mimetype="application/json")

    @app.get("/healthz")
    def healthz():
        """
        Liveness check for Render's healthCheckPath. Always 200 while the
        process is serving: a CoinGecko outage must not block a deploy or get
        the instance restarted (a restart would only cost another refresh).
        Data state is reported in the body for uptime monitors.
        """
        service = _service()
        snap = service.cache.snapshot()
        now = datetime.now(timezone.utc)
        hours = _hours_since(snap.refreshed_at, now)
        if not snap.ready:
            data_state = "warming_up"
        elif hours is not None and hours >= current_app.config["STALE_AFTER_HOURS"]:
            data_state = "stale"
        else:
            data_state = "ok"
        response = jsonify({
            "status": "ok",
            "data": data_state,
            "last_refresh": snap.refreshed_at.strftime(TIME_FORMAT) if snap.refreshed_at else None,
            "scheduler_running": service.scheduler.running,
            "version": _version(),
        })
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/status")
    def status():
        """Detailed monitoring view (no secrets)."""
        service = _service()
        snap = service.cache.snapshot()
        now = datetime.now(timezone.utc)
        pull_hours = current_app.config["PULL_TIMES_UTC"]
        next_pull = next_pull_time(now, pull_hours)
        health_status, checks = _health(service, now)
        usage = service.usage.stats()
        response = jsonify({
            "timestamp": now.strftime(TIME_FORMAT),
            "status": health_status,
            "health_checks": checks,
            "pull_schedule": {
                "daily_times": list(pull_hours),
                "next_pull": next_pull.strftime("%Y-%m-%d %H:%M UTC"),
                "hours_until_next": round((next_pull - now).total_seconds() / 3600, 2),
                "pull_times_formatted": ", ".join(f"{h}:00" for h in pull_hours) + " UTC",
            },
            "cache": {
                "last_refresh": snap.refreshed_at.strftime(TIME_FORMAT) if snap.refreshed_at else "Never",
                "hours_since_refresh": _hours_since(snap.refreshed_at, now),
                "cached_keys": sorted(snap.data.keys()),
                "failed_keys_last_refresh": list(snap.failed_keys),
                "refreshing": service.cache.refreshing,
                "last_attempt": service.cache.last_attempt_at.strftime(TIME_FORMAT)
                if service.cache.last_attempt_at else None,
                "scheduler_running": service.scheduler.running,
            },
            "api_usage": {
                **usage,
                "safety_status": "safe" if usage["projected_monthly"] <= usage["max_allowed"] else "warning",
                "note": "Counts reset when the app restarts.",
            },
            "configuration": {
                "max_requests_per_minute": current_app.config["MAX_REQUESTS_PER_MINUTE"],
                "max_monthly_calls": current_app.config["MAX_MONTHLY_API_CALLS"],
                "safety_margin": current_app.config["SAFETY_MARGIN"],
                "api_key_configured": bool(current_app.config["COINGECKO_API_KEY"]),
            },
            "version": _version(),
        })
        response.headers["Cache-Control"] = "no-store"
        return response
