from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from urllib.parse import urlparse

from flask import Flask, current_app, jsonify, render_template, request, send_from_directory, url_for

from . import display, og_image, seo
from .indicators import BREADTH_COINS, MIN_BREADTH_COINS, derive, evaluate, is_alt_season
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


def _market_view(service, now: datetime) -> dict:
    """Values, condition rows and verdict from the current snapshot (rows show "—" without data)."""
    snap = service.cache.snapshot()
    values = derive(snap.data) if snap.ready else derive({})
    stale = snap.stale_sources(now, current_app.config["STALE_AFTER_HOURS"]) if snap.ready else set()
    rows = evaluate(values, stale)
    for row in rows:
        row["bar"] = display.signal_bar(row, row["threshold"])
        row["needs"] = display.needs(row["target"])
    met_count = sum(1 for row in rows if row["met"])
    return {
        "snap": snap,
        "values": values,
        "stale": stale,
        "rows": rows,
        "met_count": met_count,
        "tally": display.tally(met_count, len(rows)),
        "skyline": display.skyline(values["alt_performance"]),
        "is_alt_season": is_alt_season(rows),
    }


def _pull_times_text(hours: tuple[int, ...]) -> str:
    times = [f"{h:02d}:00" for h in hours]
    joined = times[0] if len(times) == 1 else ", ".join(times[:-1]) + " and " + times[-1]
    return f"{joined} UTC"


def _iso_z(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _version() -> str | None:
    return os.getenv("APP_VERSION") or (os.getenv("RENDER_GIT_COMMIT") or "")[:12] or None


def register_routes(app: Flask) -> None:
    static_dir = os.path.join(app.root_path, "static")
    share_images = og_image.ShareImageCache()
    asset_versions: dict[str, str] = {}

    def asset_url(filename: str) -> str:
        """Static URL with a content hash, so browsers fetch a file again only when it changes."""
        version = asset_versions.get(filename)
        if version is None:
            try:
                with open(os.path.join(static_dir, filename), "rb") as fh:
                    version = hashlib.md5(fh.read(), usedforsecurity=False).hexdigest()[:10]
            except OSError:
                version = ""
            asset_versions[filename] = version
        if version:
            return url_for("static", filename=filename, v=version)
        return url_for("static", filename=filename)

    @app.context_processor
    def site_context():
        snap = _service().cache.snapshot()
        stamp = int(snap.changed_at.timestamp()) if snap.changed_at else None
        site_url = current_app.config["SITE_URL"]
        met = _market_view(_service(), datetime.now(timezone.utc))["met_count"]
        return {
            "site_url": site_url,
            "og_image_url": site_url + (url_for("og_image", v=stamp) if stamp else url_for("og_image")),
            "google_analytics_id": current_app.config["GOOGLE_ANALYTICS_ID"],
            "update_frequency": seo.update_frequency(current_app.config["PULL_TIMES_UTC"]),
            "asset_url": asset_url,
            "season_color": display.SEASONS[met],
            "season_color_dark": display.SEASONS_DARK[met],
            "logo_accent": display.logo_accent(met),
        }

    @app.errorhandler(404)
    def not_found(_error):
        return render_template(
            "error.html", page=seo.error_page("Page not found"), heading="Page not found",
            error="That page doesn't exist.",
        ), 404

    @app.template_filter("day")
    def day_filter(moment):
        return f"{moment.day} {moment:%B}"

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        if request.endpoint == "static" and response.status_code in (200, 304) and (
                "v" in request.args or request.path.endswith(".woff2")):
            # The address changes with the content (asset_url), and a new font gets a new name.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response

    @app.get("/")
    def index():
        service = _service()
        snap = service.cache.snapshot()
        frequency = seo.update_frequency(current_app.config["PULL_TIMES_UTC"])
        if not snap.ready:
            message = "We’re fetching the latest market figures, which usually takes a few seconds. This page will open by itself."
            # Same metadata as the dashboard: crawlers retry a 503 rather than index it.
            page = seo.home_page(None, None, False, None, frequency)
            response = current_app.make_response(
                (render_template("error.html", page=page, heading="Loading", error=message, reload_after=5), 503)
            )
            response.headers["Retry-After"] = "60"
            return response

        now = datetime.now(timezone.utc)
        view = _market_view(service, now)
        next_pull = next_pull_time(now, current_app.config["PULL_TIMES_UTC"])
        page = seo.home_page(view["values"], view["rows"], view["is_alt_season"], snap.refreshed_at, frequency)
        return render_template(
            "index.html",
            page=page,
            json_ld=seo.json_ld(current_app.config["SITE_URL"], page, snap.refreshed_at),
            v=view["values"],
            conditions=view["rows"],
            met_count=view["met_count"],
            tally=view["tally"],
            skyline=view["skyline"],
            is_alt_season=view["is_alt_season"],
            stale_sources=view["stale"],
            refreshed_at=snap.refreshed_at,
            next_pull=next_pull,
            refreshing=service.cache.refreshing,
            target_at=display.TARGET_AT,
        )

    @app.get("/methodology")
    def methodology():
        service = _service()
        now = datetime.now(timezone.utc)
        view = _market_view(service, now)
        snap = view["snap"]
        page = seo.methodology_page()
        return render_template(
            "methodology.html",
            page=page,
            json_ld=seo.json_ld(current_app.config["SITE_URL"], page),
            v=view["values"],
            rows=view["rows"],
            met_count=view["met_count"],
            is_alt_season=view["is_alt_season"],
            refreshed_at=snap.refreshed_at if snap.ready else None,
            target_at=display.TARGET_AT,
            pull_times_formatted=_pull_times_text(current_app.config["PULL_TIMES_UTC"]),
            breadth_coins=BREADTH_COINS,
            min_breadth_coins=MIN_BREADTH_COINS,
        )

    @app.get("/og-image.png", endpoint="og_image")
    def og_image_png():
        """Link-preview image with the current verdict (see app/og_image.py)."""
        service = _service()
        snap = service.cache.snapshot()
        config = current_app.config
        host = urlparse(config["SITE_URL"]).netloc.removeprefix("www.")
        frequency = seo.update_frequency(config["PULL_TIMES_UTC"])
        if snap.ready:
            view = _market_view(service, datetime.now(timezone.utc))
            png = share_images.get(snap.changed_at, lambda: og_image.render(
                view["met_count"], view["is_alt_season"], view["tally"], view["skyline"], snap.refreshed_at, host))
        else:
            png = share_images.get(None, lambda: og_image.render(
                0, False, f"Five market signals, checked {frequency}.", None, None, host))
        response = current_app.response_class(png, mimetype="image/png")
        response.headers["Cache-Control"] = "public, max-age=3600"
        return response

    @app.get("/changelog")
    def changelog():
        return render_template("changelog.html", page=seo.changelog_page())

    @app.get("/favicon.ico")
    def favicon():
        return send_from_directory(os.path.join(static_dir, "images"), "favicon.ico",
                                   mimetype="image/vnd.microsoft.icon")

    @app.get("/robots.txt")
    def robots():
        response = current_app.response_class(seo.robots_txt(current_app.config["SITE_URL"]), mimetype="text/plain")
        response.headers["Cache-Control"] = "public, max-age=86400"
        return response

    @app.get("/sitemap.xml")
    def sitemap():
        snap = _service().cache.snapshot()
        entries = [
            ("/", _iso_z(snap.refreshed_at) if snap.refreshed_at else None),
            ("/methodology", seo.METHODOLOGY_UPDATED),
            ("/changelog", None),
        ]
        response = current_app.response_class(
            seo.sitemap_xml(current_app.config["SITE_URL"], entries), mimetype="application/xml")
        response.headers["Cache-Control"] = "public, max-age=3600"
        return response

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
        response.headers["X-Robots-Tag"] = "noindex"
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
                "stale_sources": sorted(snap.stale_sources(now, current_app.config["STALE_AFTER_HOURS"])),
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
        response.headers["X-Robots-Tag"] = "noindex"
        return response
