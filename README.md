# Alt Season Indicators Dashboard

A dashboard, updated twice a day, that checks five market signals to show whether we're in an "alt season": a period when altcoins as a group outperform Bitcoin.

## Features

- Five alt season conditions, each with its value, target and whether it is met
- Context indicators: Bitcoin 30-day change, Bitcoin RSI (14-day), altcoin market cap and dominance
- Data from CoinGecko and alternative.me, refreshed twice a day (14:00 and 22:00 UTC) in the background
- A methodology page (`/methodology`) explaining each signal, its target and its data source
- Link previews that show the current verdict (`/og-image.png`, regenerated after each refresh)
- TradingView charts, dark/light mode, mobile layout

## Indicator Logic

All values are derived in `app/indicators.py`, and every condition and threshold is defined once there (`CONDITIONS`).

**What counts as an altcoin.** CoinGecko's total crypto market cap includes stablecoins and tokenized real-world assets: gold tokens, tokenized treasuries and money-market funds, even a tokenized home-equity loan fund that ranks in the top 10. Together they are 15-20% of the total. They are not altcoins, so every altcoin and dominance figure here excludes them (CoinGecko categories `stablecoins` and `tokenized-products`). The "crypto market" is the total minus those assets.

### Alt season conditions

The dashboard answers "Yes." only when all five are on.

| Condition | Target | How it is measured |
| --- | --- | --- |
| Bitcoin dominance | < 45% | BTC market cap / (BTC + altcoin market caps), added up over the 1,000 largest coins, excl. stablecoins and tokenized assets. Past alt seasons peaked with BTC dominance around 33-42% at a time when stablecoins were 1-6% of the market; including today's ~18% share of stablecoins and tokenized assets would make dominance look ~12 points lower than it is. The standard figure (incl. stablecoins) is shown alongside. |
| ETH/BTC | > 0.07 | CoinGecko ETH price in BTC. |
| Altcoins beating Bitcoin | >= 75% | Share of the 50 largest altcoins (excl. stablecoins and tokenized assets) whose 30-day return beat Bitcoin's, as `(1 + alt) / (1 + btc) - 1 > 0`. This is the breadth measure behind the common "altcoin season index" (75%), on a 30-day window because CoinGecko does not offer 90-day changes. |
| Altcoin trading | > 60% | Altcoin volume / (Bitcoin + altcoin volume) over the top 250 coins by market cap, excluding stablecoins and tokenized assets. Not reported while CoinGecko shows Bitcoin volume under 0.5% of its market cap: that is bad data (seen on 3 days in 2026) and would read as ~98%. |
| Fear & Greed | > 65 | alternative.me Fear & Greed Index. |

### Context (not conditions)

- **Bitcoin 30-day change** (USD). A falling Bitcoin is consistent with rotation into alts but also with a market-wide sell-off, so it is shown, not scored.
- **Bitcoin RSI (14-day)**: the standard RSI with Wilder's smoothing on daily closes over one year of data (the same formula as TradingView).
- **Median top-10 alt vs BTC (30d)**, **altcoin market cap** and **altcoin dominance**, all excluding stablecoins and tokenized assets.

### Changes in this methodology (December 2026)

| Before | Problem | Now |
| --- | --- | --- |
| "Top 10 alts vs BTC": average 30-day change from CoinGecko with `vs_currency=btc` | CoinGecko returns the **USD** change in that field even for `vs_currency=btc` (Bitcoin shows -28% "vs BTC"), so the indicator measured USD performance. On 17 Dec 2026 it read -14.5% while the top alts had actually gained ~+13% against BTC. An average is also skewed by a single outlier, and the set included a tokenized loan fund. | Breadth of the top 50 alts vs BTC, computed explicitly, plus the median of the top 10 as context. |
| Bitcoin RSI "(14-day)" | Computed on 4-hour candles (CoinGecko's OHLC granularity for 14 days) with a non-standard EMA, so it was a ~2-day RSI: it read 57 "Neutral" when the daily RSI was 34. | Daily closes, Wilder's smoothing. |
| Bitcoin dominance, altcoin market cap and dominance included stablecoins | Stablecoins (~16% of the market) counted as altcoins: altcoin market cap was overstated by ~$300B and BTC dominance understated by ~10 points versus its historical thresholds. | Stablecoins and tokenized assets excluded; the standard BTC dominance is shown alongside. |
| Bitcoin dominance and the altcoin total were derived from CoinGecko's `global` market total | That total is smaller than the sum of CoinGecko's own coins (by $60-90B on 28 Dec 2026) and moved by $30B within hours while the coins did not. Dominance read 2-4 points too high (67.0% instead of 64.5%). | Market caps are added up over the 1,000 largest coins, all from one list. |
| Condition "BTC monthly ROI < 0%" | Does not separate rotation from a crash, and the Fear & Greed Index is largely driven by Bitcoin's own momentum, so "BTC down" and "greed > 65" rarely hold together, making the all-conditions headline almost unreachable. | Shown as context only. |
| Altcoin volume summed over every listed coin (~17,000, 68 API calls) | The long tail of thinly and wash-traded tokens added ~5 points to the share. | Top 250 coins only. |
| Missing data shown as 0 | A failed fetch displayed e.g. "0.00%" and could count toward or against a condition. | Shown as "—", condition counted as not met, and values that could not be refreshed are marked "stale". |

## How data is refreshed

- A background thread in the web process pulls every source at **14:00 and 22:00 UTC** (`PULL_TIMES_UTC`), and once at startup if the last scheduled pull was missed. Page requests never call CoinGecko.
- A refresh costs **10 CoinGecko calls** and takes a few seconds: `global` (the published dominance, for comparison), `simple/price` (ETH/BTC), `coins/bitcoin/market_chart` (365 daily closes), `coins/markets` (top 1,000, 4 pages), and the `stablecoins` (2 pages) and `tokenized-products` categories. Two pulls a day is ~600 calls a month, so hourly pulls (~7,200) would also fit the Demo plan's 10,000.
- A refresh builds a new snapshot and swaps it in, so visitors never see a cleared or half-updated cache. A source that fails keeps its previous value and is marked stale once it is older than the longest gap between pulls plus an hour. A source that fails is retried on its own after 15 minutes, then 30, then hourly; until there is something to show, the first retry comes after a minute.
- The last snapshot is written to `CACHE_SNAPSHOT_PATH`, so a restarted worker serves it immediately. Until the first refresh after a deploy finishes, `/` returns a "loading" page with HTTP 503.

### External APIs

- CoinGecko Demo API: 30 calls/minute, 10,000 calls/month (budget enforced at 80%, with back-off on HTTP 429).
- Fear & Greed Index: `https://api.alternative.me/fng/`.
- TradingView chart widgets: `CRYPTOCAP:BTC.D`, `CRYPTOCAP:TOTAL2`, `BINANCE:ETHBTC`, `CRYPTOCAP:TOTAL2/CRYPTOCAP:TOTAL`. These are TradingView's own indices and include stablecoins.

## Project layout

```
app/
  __init__.py     # create_app(): config, CoinGecko client, cache, scheduler, routes
  config.py       # settings from environment variables
  coingecko.py    # HTTP client: rate limiter, monthly budget, 429 back-off
  sources.py      # raw data from CoinGecko and alternative.me
  indicators.py   # indicator definitions, alt season conditions
  display.py      # bar lengths, altcoin chart, colours and wording for the pages
  cache.py        # snapshot cache with on-disk copy
  scheduler.py    # background refresher (pull schedule)
  routes.py       # pages, /healthz, /status, robots/sitemap/manifest, share image
  seo.py          # page titles, descriptions, JSON-LD, sitemap, robots.txt
  og_image.py     # 1200x630 link-preview image (Pillow)
  templates/      # base.html is the frame of every page
  assets/         # fonts and logo for the share image
  static/         # stylesheet, script, fonts, icons
video_studio/     # makes the TikTok videos; pull_data.py reuses indicators.py, sources.py and the home page
wsgi.py           # WSGI entry point (wsgi:app)
gunicorn.conf.py  # 1 worker x 8 threads (see file for why)
render.yaml       # Render Blueprint
tests/
```

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add your CoinGecko Demo API key
python wsgi.py                  # http://localhost:8000
# or with gunicorn, as on Render:
gunicorn -c gunicorn.conf.py wsgi:app
python -m pytest tests -q
```

### Styles

`app/static/css/site.css` is written by hand; there is no build step. The page colour follows the number of signals that are on, from cold violet (none) to orange (all five): see `SEASONS` in `app/display.py`, which also scales the bars. The share image uses the same colours.

Type is Besley and Libre Franklin (both OFL), served from `app/static/fonts/`. `app/assets/fonts/` holds fixed-weight copies for the share image, because Pillow can't read WOFF2.

## Deploying on Render

`render.yaml` defines one web service (`altsignal-web`, Python 3.12, Starter plan):

- **Build**: `pip install -r requirements.txt`
- **Start**: `env GUNICORN_CMD_ARGS= gunicorn -c gunicorn.conf.py --access-logfile - wsgi:app`. `GUNICORN_CMD_ARGS` is cleared because Render uses it to add `--preload`, which overrides `gunicorn.conf.py`. Deliberately **one worker** with threads: the cache and its refresher live in the worker, and a second worker would double CoinGecko usage.
- **Health check**: `/healthz` always returns 200 while the app is serving and reports the data state (`ok`, `stale`, `warming_up`) in its body, so a CoinGecko outage does not block a deploy.
- **Plan**: Starter, not Free. A free instance sleeps after 15 idle minutes, so scheduled pulls would not run and each wake-up would cost a full refresh.

### Setup checklist

1. In Render: **New > Blueprint**, pick this repository; it reads `render.yaml`.
2. When prompted, set `COINGECKO_API_KEY` (and `GOOGLE_ANALYTICS_ID` if used).
3. Deploy, then check `https://<service>.onrender.com/healthz` until `"data": "ok"` (the first refresh takes a few seconds) and open `/`.
4. **Custom domain**: in the service's Settings > Custom Domains add `thealtsignal.com` and `www.thealtsignal.com`, then create the DNS records Render shows at your DNS provider. Render issues the TLS certificates. `SITE_URL` (default `https://www.thealtsignal.com`) must be the address the site is served at, since canonical links, the sitemap and link previews use it.
5. Once the domain serves from Render, disable the PythonAnywhere web app.
6. **Search engines**: in Google Search Console (and Bing Webmaster Tools) verify the domain and submit `https://www.thealtsignal.com/sitemap.xml`.

### Environment variables

| Name | Default | Purpose |
| --- | --- | --- |
| `COINGECKO_API_KEY` | none | CoinGecko Demo API key (secret) |
| `GOOGLE_ANALYTICS_ID` | none | GA measurement ID; analytics tag omitted if unset |
| `SITE_URL` | `https://www.thealtsignal.com` | Public address used for canonical links, the sitemap and link previews |
| `PULL_TIMES_UTC` | `14,22` | Scheduled pull hours (UTC) |
| `TRUSTED_PROXY_COUNT` | `0` (`1` on Render) | Proxies whose `X-Forwarded-*` headers are trusted |
| `CACHE_SNAPSHOT_PATH` | `/tmp/altsignal-cache.json` | On-disk copy of the last data |
| `ENABLE_SCHEDULER` | `true` | Turn off the background refresher (tests) |
| `GUNICORN_THREADS` | `8` | Threads in the single worker |

### Monitoring

- `/healthz`: liveness plus data state, last refresh time and deployed commit.
- `/status`: health checks, pull schedule, cache details and API usage (counts reset when the app restarts).

Both send `X-Robots-Tag: noindex` so they stay out of search results.

## Search and sharing

- **Titles and descriptions**: the dashboard's description states the current verdict and key values ("Not alt season: 1 of 5 signals met on 17 Dec 2026. BTC dominance 66.1% ..."), kept under 160 characters. Wording lives in `app/seo.py`.
- **Logo**: the alt cube, in the header, footer, icons and share image. Every copy is drawn by `video_studio/brand/source/site.js`; its orange side turns yellow when the page is orange (`display.logo_accent`).
- **Link previews**: Open Graph and Twitter card tags on every page. `og:image` points to `/og-image.png?v=<last refresh>`, so X, Telegram and others fetch a fresh image after each update instead of a cached one.
- **Structured data**: JSON-LD `WebSite` and `Organization` (site name and logo in search results) plus a `WebPage` with `dateModified` set to the last refresh. No ratings or reviews: Google treats invented ones as spam.
- **Crawling**: `/robots.txt` and `/sitemap.xml` are generated from `SITE_URL`; the sitemap lists the three pages, with the dashboard's `lastmod` set to the last refresh. Unknown URLs return a real 404 marked `noindex`. While data is loading the dashboard returns 503 with `Retry-After`, which crawlers retry rather than index.
- **Speed**: one small stylesheet and two self-hosted fonts instead of the Tailwind development CDN script, and a small favicon (`favicon.ico`, PNG icons drawn from the logo) instead of the 2.4 MB SVG.
- **Changelog**: its entries are in an embedded Notion page, which search engines do not index as part of `/changelog`. Writing the entries into the template would let them count.

## Links

- [Buy Me a Coffee](https://buymeacoffee.com/thealtsignal)
- [The Alt Signal](https://www.thealtsignal.com/)
- [How it works](https://www.thealtsignal.com/methodology)
- [Changelog](https://www.thealtsignal.com/changelog)
- [Alt Season Telegram Channel](https://t.me/thealtsignal)