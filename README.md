# Alt Season Indicators Dashboard

A real-time dashboard that tracks and analyzes various cryptocurrency market indicators to determine if we're in an "alt season" - a period when altcoins significantly outperform Bitcoin.

## Features

- Real-time market data from CoinGecko API
- Multiple indicator tracking:
  - Bitcoin Dominance
  - ETH/BTC Ratio
  - Fear & Greed Index
  - Bitcoin RSI (14-day)
  - Top 10 Altcoin Performance (30-day)
  - Altcoin Volume Dominance (24h)
  - Altcoin Market Cap Dominance
  - BTC Monthly ROI (30-day)
- Background refresh twice a day (14:00 and 22:00 UTC), served from memory
- Intelligent rate limiting (30 calls/minute)
- Stablecoin exclusion for accurate altcoin metrics
- Server-side caching to respect API limits
- Dark/Light mode support
- Mobile responsive design

## Indicator Logic

### Primary Indicators

1. **Bitcoin Dominance** (< 45%)
   - Measures Bitcoin's market cap as a percentage of total crypto market cap
   - Lower dominance suggests money flowing into altcoins
   - Historical alt seasons typically occur below 45%
   - Data source: CoinGecko `/global` endpoint

2. **ETH/BTC Ratio** (> 0.07)
   - Measures Ethereum's strength against Bitcoin
   - Higher ratio indicates altcoin market strength
   - ETH often leads altcoin movements
   - Data source: CoinGecko `/simple/price` endpoint

3. **Fear & Greed Index** (> 65)
   - Market sentiment indicator from 0-100
   - Above 65 indicates "Greed" or "Extreme Greed"
   - Alt seasons typically occur during high greed periods
   - Data source: `api.alternative.me/fng/`

### Supporting Indicators

4. **BTC Monthly ROI** (< 0%)
   - Bitcoin's 30-day return on investment
   - Negative ROI suggests capital moving from BTC to alts
   - Helps confirm market rotation
   - Data source: CoinGecko market chart endpoint

5. **Top 10 Alts Performance** (> 10%)
   - Average 30-day performance of top 10 altcoins vs BTC
   - **Excludes stablecoins** (USDT, USDC, BUSD, etc.) for accurate altcoin performance
   - Strong outperformance indicates alt season momentum
   - Data source: CoinGecko `/coins/markets` with stablecoin filtering

6. **Altcoin Volume Dominance (24h)** (> 60%)
   - Percentage of total market volume in altcoins over the past 24 hours
   - **Excludes stablecoins** for accurate volume analysis
   - High volume suggests active alt trading and market participation
   - 24h timeframe captures real-time market sentiment
   - Data source: CoinGecko `/coins/markets` with pagination

7. **Bitcoin RSI (14-day)** 
   - Relative Strength Index using 14-period exponential moving average
   - Uses hourly OHLC data for accuracy
   - Standard interpretation: < 30 oversold, > 70 overbought
   - Data source: CoinGecko OHLC endpoint

8. **Altcoin Market Cap Dominance**
   - Ratio of total altcoin market cap to total crypto market cap
   - Excludes Bitcoin from calculation
   - Shows altcoin market share trends
   - Data source: Derived from Bitcoin dominance data

### Alt Season Detection

The dashboard considers it an alt season when **ALL** of the following conditions are met:

- Bitcoin Dominance is below 45%
- ETH/BTC Ratio is above 0.07
- Fear & Greed Index is above 65
- BTC Monthly ROI is below 0%
- Top 10 Alts Performance is above 10%
- Altcoin Volume Dominance is above 60%

## How data is refreshed

- A background thread in the web process pulls every indicator at **14:00 and 22:00 UTC** (`PULL_TIMES_UTC`), and once at startup if the last scheduled pull was missed. Page requests never call CoinGecko.
- A refresh builds a new snapshot and swaps it in, so visitors never see a cleared or half-updated cache. An indicator whose fetch fails keeps its previous value (listed under `failed_keys_last_refresh` on `/status`); a refresh that gets nothing at all is retried every 15 minutes.
- The last snapshot is written to `CACHE_SNAPSHOT_PATH` so a restarted worker serves it immediately. Render wipes the disk on each deploy, so a deploy starts with one refresh; until it finishes (a few minutes, mostly the volume pages) `/` returns a "loading" page with HTTP 503.
- **Rate limits**: 30 calls/minute (sliding window), a monthly budget of 80% of 10,000 calls, and back-off on HTTP 429. A full refresh is about 75 calls, so two a day is roughly 4,500 a month.
- **Stablecoins** come from CoinGecko's `stablecoins` category, refetched at most once a day, and are excluded from Top 10 Alts Performance and Volume Dominance.

## Data Sources & APIs

### CoinGecko API Endpoints

1. **Bitcoin Dominance**
   ```
   GET /global
   Response: market_cap_percentage.btc
   ```

2. **ETH/BTC Ratio**
   ```
   GET /simple/price
   Params: ids=ethereum,bitcoin&vs_currencies=usd
   Calculation: eth_price / btc_price
   ```

3. **BTC Monthly ROI**
   ```
   GET /coins/bitcoin/market_chart
   Params: vs_currency=usd&days=30&interval=daily
   Calculation: ((end_price - start_price) / start_price) * 100
   ```

4. **Top 10 Alts Performance**
   ```
   GET /coins/markets
   Params: vs_currency=btc&order=market_cap_desc&per_page=20&sparkline=false&price_change_percentage=30d
   Note: Excludes Bitcoin and stablecoins, takes top 10 after filtering
   ```

5. **Altcoin Volume Dominance (24h)**
   ```
   GET /coins/markets (with pagination)
   Params: vs_currency=usd&per_page=250&price_change_percentage=24h&order=market_cap_desc
   Note: Excludes stablecoins, calculates (altcoin_volume / (btc_volume + altcoin_volume)) * 100
   ```

6. **Bitcoin RSI**
   ```
   GET /coins/bitcoin/ohlc
   Params: vs_currency=usd&days=14
   Note: Uses hourly data for 14-period RSI calculation
   ```

7. **Stablecoin Identification**
   ```
   GET /coins/markets
   Params: category=stablecoins&vs_currency=usd&per_page=250&order=market_cap_desc
   Note: Cached for 24 hours, used across multiple indicators
   ```

### External APIs

1. **Fear & Greed Index**
   ```
   GET https://api.alternative.me/fng/
   Response: Current market sentiment (0-100)
   ```

2. **TradingView Charts**
   ```
   Symbols Used:
   - CRYPTOCAP:BTC.D (Bitcoin Dominance)
   - CRYPTOCAP:TOTAL2 (Altcoin Market Cap)
   - BINANCE:ETHBTC (ETH/BTC Ratio)
   - TOTAL2/TOTAL (Altcoin Dominance)
   ```

## Project layout

```
app/
  __init__.py     # create_app(): config, CoinGecko client, cache, scheduler, routes
  config.py       # settings from environment variables
  coingecko.py    # HTTP client: rate limiter, monthly budget, 429 back-off
  indicators.py   # indicator fetchers and calculations
  cache.py        # snapshot cache with on-disk copy
  scheduler.py    # background refresher (pull schedule)
  routes.py       # pages, /healthz, /status, robots/sitemap/manifest
  templates/  static/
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
# or, as on Render:
gunicorn -c gunicorn.conf.py wsgi:app
python -m pytest tests -q
```

## Deploying on Render

`render.yaml` defines one web service (`altsignal-web`, Python 3.12, Starter plan):

- **Build**: `pip install -r requirements.txt`
- **Start**: `gunicorn -c gunicorn.conf.py wsgi:app`. Deliberately **one worker** with threads: the cache and its refresher live in the worker, and a second worker would double CoinGecko usage.
- **Health check**: `/healthz` always returns 200 while the app is serving and reports the data state (`ok`, `stale`, `warming_up`) in its body, so a CoinGecko outage does not block a deploy.
- **Plan**: Starter, not Free. A free instance sleeps after 15 idle minutes, so scheduled pulls would not run and each wake-up would cost a full refresh.

### Setup checklist

1. In Render: **New > Blueprint**, pick this repository; it reads `render.yaml`.
2. When prompted, set `COINGECKO_API_KEY` (and `GOOGLE_ANALYTICS_ID` if used).
3. Deploy, then check `https://<service>.onrender.com/healthz` until `"data": "ok"` (the first refresh takes a few minutes) and open `/`.
4. **Custom domain**: in the service's Settings > Custom Domains add `thealtsignal.com` and `www.thealtsignal.com`, then create the DNS records Render shows at your DNS provider. Render issues the TLS certificates.
5. Once the domain serves from Render, disable the PythonAnywhere web app.

### Environment variables

| Name | Default | Purpose |
| --- | --- | --- |
| `COINGECKO_API_KEY` | none | CoinGecko Demo API key (secret) |
| `GOOGLE_ANALYTICS_ID` | none | GA measurement ID; analytics tag omitted if unset |
| `PULL_TIMES_UTC` | `14,22` | Scheduled pull hours (UTC) |
| `TRUSTED_PROXY_COUNT` | `0` (`1` on Render) | Proxies whose `X-Forwarded-*` headers are trusted |
| `CACHE_SNAPSHOT_PATH` | `/tmp/altsignal-cache.json` | On-disk copy of the last data |
| `ENABLE_SCHEDULER` | `true` | Turn off the background refresher (tests) |
| `GUNICORN_THREADS` | `8` | Threads in the single worker |

### Monitoring

- `/healthz`: liveness plus data state, last refresh time and deployed commit.
- `/status`: health checks, pull schedule, cache details and API usage (counts reset when the app restarts).

## Links

- [Buy Me a Coffee](https://buymeacoffee.com/thealtsignal)
- [Alt Season Indicators](https://thealtsignal.com/alt-season-indicators)
- [Changelog](https://thealtsignal.com/changelog)
- [Alt Season Telegram Channel](https://t.me/thealtsignal)