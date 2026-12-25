from flask import Flask, jsonify, render_template, send_from_directory
from datetime import datetime, timezone, timedelta
import requests
import time
from functools import wraps
import logging
import os
from dotenv import load_dotenv

# RSI Implementation: Standard 14-day RSI (Wilder's smoothing) on daily closes
# Data Source: CoinGecko market_chart endpoint, with extra history so the smoothing settles

# Load environment variables
load_dotenv()

# Configuration
class Config:
    COINGECKO_API_URL = "https://api.coingecko.com/api/v3/"
    FEAR_GREED_API = "https://api.alternative.me/fng/"
    API_KEY = os.getenv('COINGECKO_API_KEY')
    GOOGLE_ANALYTICS_ID = os.getenv('GOOGLE_ANALYTICS_ID')
    # Updated to 2 pulls per day instead of hourly
    CACHE_TIMEOUT = 720  # minutes (12 hours = 720 minutes)
    CACHE_CLEANUP_AGE = 1440  # minutes (24 hours = 1440 minutes)
    # Rate limiting: 30 calls per minute = 1 call every 2 seconds
    API_RATE_LIMIT_DELAY = 2.1  # seconds (slightly over 2 to be safe)
    MAX_REQUESTS_PER_MINUTE = 30
    # API usage tracking
    MAX_MONTHLY_API_CALLS = 10000
    SAFETY_MARGIN = 0.8  # Use only 80% of available calls for safety
    # Daily pull schedule (UTC times)
    PULL_TIMES = [14, 22]  # 2 PM and 10 PM UTC
    # Stablecoin list is refetched once it is older than this
    STABLECOIN_CACHE_HOURS = 24
    # Metrics that fail to refresh are retried on later visits, a limited number of
    # times so an API outage can't burn through the monthly call budget
    FAILED_REFRESH_RETRIES = 3
    FAILED_REFRESH_RETRY_MINUTES = 10
    # RSI settings
    RSI_PERIOD = 14
    RSI_HISTORY_DAYS = 120

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CacheManager:
    def __init__(self):
        self.cache = {
            'metadata': {
                'last_refresh': None,
                'next_refresh': None,
                'cache_hits': 0
            }
        }
        # API usage tracking
        self.api_calls_this_month = 0
        self.month_start = datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    
    def get(self, key):
        if key in self.cache:
            return self.cache[key]
        return None

    def set(self, key, value, timestamp):
        self.cache[key] = (value, timestamp)
        self.update_metadata(timestamp)

    def update_metadata(self, timestamp):
        self.cache['metadata'].update({
            'last_refresh': timestamp,
            'next_refresh': timestamp + timedelta(minutes=Config.CACHE_TIMEOUT)
        })

    def track_api_call(self):
        """Track API call usage and check monthly limits"""
        current_time = datetime.now(timezone.utc)
        
        # Check if we're in a new month
        if current_time.month != self.month_start.month or current_time.year != self.month_start.year:
            self.api_calls_this_month = 0
            self.month_start = current_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        
        self.api_calls_this_month += 1
        
        # Check if we're approaching the limit
        max_allowed = int(Config.MAX_MONTHLY_API_CALLS * Config.SAFETY_MARGIN)
        if self.api_calls_this_month >= max_allowed:
            return False
        
        return True

    def get_api_usage_stats(self):
        """Get current API usage statistics"""
        max_allowed = int(Config.MAX_MONTHLY_API_CALLS * Config.SAFETY_MARGIN)
        return {
            'calls_used': self.api_calls_this_month,
            'calls_remaining': max_allowed - self.api_calls_this_month,
            'month_start': self.month_start.strftime("%Y-%m-%d"),
            'usage_percentage': (self.api_calls_this_month / max_allowed) * 100
        }
    
    def get_stablecoin_ids(self):
        """Get cached stablecoin IDs, refetching when missing or older than 24 hours.

        Returns None if no complete list is available, so callers don't count
        stablecoins as altcoins.
        """
        cached_ids, fetched_at = self.cache.get('stablecoin_ids', (None, None))
        now = datetime.now(timezone.utc)
        if cached_ids and now - fetched_at < timedelta(hours=Config.STABLECOIN_CACHE_HOURS):
            return cached_ids
        
        stablecoin_ids = self._fetch_stablecoin_ids()
        if not stablecoin_ids:
            # Never cache a failed or partial fetch; an older complete list still works
            logger.warning("⚠️ STABLECOINS: Fetch failed, " + ("using previous list" if cached_ids else "no list available"))
            return cached_ids
        
        self.set('stablecoin_ids', stablecoin_ids, now)
        return stablecoin_ids

    def _fetch_stablecoin_ids(self):
        """Fetch every page of stablecoin IDs, or None if any page fails"""
        stablecoin_ids = set()
        per_page = 250
        
        # Safety limit of 50 pages to prevent infinite loops
        for page in range(1, 51):
            stablecoin_data = make_coingecko_request('coins/markets', {
                'vs_currency': 'usd',
                'category': 'stablecoins',
                'per_page': per_page,
                'page': page,
                'order': 'market_cap_desc'
            })
            
            if stablecoin_data is None:
                return None
            
            stablecoin_ids.update(coin['id'] for coin in stablecoin_data if 'id' in coin)
            
            if len(stablecoin_data) < per_page:
                break
            
            time.sleep(0.5)  # Rate limiting
        
        return stablecoin_ids

    def cleanup(self):
        current_time = datetime.now(timezone.utc)
        expired_keys = []
        
        # Only clean up very old cache entries (older than 24 hours) to avoid
        # forcing fresh API calls unnecessarily
        for key, value in self.cache.items():
            if key != 'metadata':  # Skip the metadata entry
                try:
                    result, timestamp = value  # Safely unpack
                    # Only remove entries older than 24 hours (1440 minutes)
                    if (current_time - timestamp).total_seconds() > Config.CACHE_CLEANUP_AGE * 60:
                        expired_keys.append(key)
                except ValueError:
                    # Skip malformed cache entries
                    expired_keys.append(key)
        
        # Remove expired keys
        for key in expired_keys:
            del self.cache[key]

cache_manager = CacheManager()

class RateLimiter:
    def __init__(self, max_requests_per_minute=30):
        self.max_requests = max_requests_per_minute
        self.requests = []
    
    def can_make_request(self):
        current_time = time.time()
        # Remove requests older than 1 minute
        self.requests = [req_time for req_time in self.requests if current_time - req_time < 60]
        
        if len(self.requests) < self.max_requests:
            self.requests.append(current_time)
            return True
        return False
    
    def wait_if_needed(self):
        while not self.can_make_request():
            wait_time = 60 - (time.time() - self.requests[0])
            if wait_time > 0:
                time.sleep(min(wait_time, 1))  # Wait up to 1 second at a time
            else:
                time.sleep(1)  # Wait 1 second and check again

# Create rate limiter instance after class definition
rate_limiter = RateLimiter(Config.MAX_REQUESTS_PER_MINUTE)

def preload_cache():
    """Load all metrics into the centralized cache"""
    centralized_cache.refresh_all_data()

class CentralizedCache:
    # Metric key -> name shown to visitors
    METRICS = {
        'market_data': 'Bitcoin Dominance and Altcoin Market Cap',
        'eth_btc_ratio': 'ETH/BTC Ratio',
        'bitcoin_rsi': 'Bitcoin RSI',
        'btc_monthly_roi': 'BTC Monthly ROI',
        'top10_alts_performance': 'Top 10 Alts',
        'altcoin_volume_dominance': 'Altcoin Volume',
        'fear_greed': 'Fear & Greed Index'
    }
    
    def __init__(self):
        self.data = {}
        self.last_refresh = None
        self.cache_hits = 0
        self.failed_keys = []
        self.retries_left = 0
        self.next_retry = None
    
    def refresh_all_data(self):
        """Fetch every metric and cache it"""
        logger.info("🔄 CENTRALIZED REFRESH: Fetching all data")
        self.retries_left = Config.FAILED_REFRESH_RETRIES
        self._refresh(list(self.METRICS))
    
    def retry_due(self):
        """Whether metrics that failed to refresh should be tried again now"""
        return bool(self.failed_keys and self.retries_left > 0
                    and datetime.now(timezone.utc) >= self.next_retry)
    
    def retry_failed(self):
        """Fetch only the metrics that failed last time"""
        logger.info(f"🔁 RETRYING FAILED METRICS: {', '.join(self.failed_keys)}")
        self.retries_left -= 1
        self._refresh(self.failed_keys)
    
    def _refresh(self, keys):
        """Fetch the given metrics, keeping the previous value of any that fail"""
        fetchers = {
            'market_data': self._fetch_market_data,
            'eth_btc_ratio': self._fetch_eth_btc_ratio,
            'bitcoin_rsi': self._fetch_bitcoin_rsi,
            'btc_monthly_roi': self._fetch_btc_monthly_roi,
            'top10_alts_performance': self._fetch_top10_alts_performance,
            'altcoin_volume_dominance': self._fetch_altcoin_volume_dominance,
            'fear_greed': self._fetch_fear_greed_index
        }
        
        failed = []
        for key in keys:
            try:
                value = fetchers[key]()
            except Exception as e:
                logger.error(f"❌ FETCH ERROR: {key}: {type(e).__name__}: {e}")
                value = None
            
            if value is None:
                failed.append(key)
            else:
                self.data[key] = value
        
        now = datetime.now(timezone.utc)
        self.failed_keys = failed
        self.next_retry = now + timedelta(minutes=Config.FAILED_REFRESH_RETRY_MINUTES)
        if len(failed) < len(keys):
            self.last_refresh = now
        
        if failed:
            logger.warning(f"⚠️ REFRESH INCOMPLETE: Failed: {', '.join(failed)} (previous values kept)")
        else:
            logger.info("✅ CENTRALIZED REFRESH: All requested data refreshed successfully")
    
    def get(self, key):
        """Get data from cache, or None if it has never been fetched"""
        self.cache_hits += 1
        return self.data.get(key)
    
    def get_cache_status(self):
        """Get current cache status"""
        current_time = datetime.now(timezone.utc)
        
        if self.last_refresh:
            time_since_refresh = current_time - self.last_refresh
            hours_since = time_since_refresh.total_seconds() / 3600
        else:
            hours_since = None
        
        # Get next scheduled pull time
        next_pull = get_next_pull_time()
        time_until_pull = next_pull - current_time
        hours_until_pull = time_until_pull.total_seconds() / 3600
        
        return {
            'last_refresh': self.last_refresh.strftime("%Y-%m-%d %H:%M:%S UTC") if self.last_refresh else "Never",
            'next_scheduled_pull': next_pull.strftime("%Y-%m-%d %H:%M UTC"),
            'hours_since_refresh': round(hours_since, 1) if hours_since is not None else None,
            'hours_until_next_pull': round(hours_until_pull, 1),
            'cache_hits': self.cache_hits,
            'cached_keys': list(self.data.keys()),
            'failed_metrics': [self.METRICS[key] for key in self.failed_keys],
            'refresh_schedule': f"Only at {', '.join([f'{h}:00' for h in Config.PULL_TIMES])} UTC"
        }
    
    # Private fetch methods. Each returns None on failure so the old value is kept.
    def _fetch_market_data(self):
        data = make_coingecko_request('global')
        if not data:
            return None
        market_data = data['data']
        if market_data['total_market_cap']['usd'] <= 0 or market_data['market_cap_percentage']['btc'] <= 0:
            return None
        return market_data
    
    def _fetch_eth_btc_ratio(self):
        data = make_coingecko_request('simple/price', {
            'ids': 'ethereum,bitcoin',
            'vs_currencies': 'usd'
        })
        if not data:
            return None
        return data['ethereum']['usd'] / data['bitcoin']['usd']
    
    def _fetch_bitcoin_rsi(self):
        data = make_coingecko_request('coins/bitcoin/market_chart', {
            'vs_currency': 'usd',
            'days': str(Config.RSI_HISTORY_DAYS),
            'interval': 'daily'
        })
        if not data:
            return None
        return calculate_rsi([price for _, price in data['prices']], Config.RSI_PERIOD)
    
    def _fetch_btc_monthly_roi(self):
        try:
            data = make_coingecko_request('coins/bitcoin/market_chart', {
                'vs_currency': 'usd',
                'days': '30',
                'interval': 'daily'
            })
            
            if data and 'prices' in data:
                start_price = data['prices'][0][1]
                end_price = data['prices'][-1][1]
                roi = ((end_price - start_price) / start_price) * 100
                return roi
        except Exception as e:
            pass
        return None
    
    def _fetch_top10_alts_performance(self):
        try:
            stablecoin_ids = cache_manager.get_stablecoin_ids()
            if stablecoin_ids is None:
                return None
            
            data = make_coingecko_request('coins/markets', {
                'vs_currency': 'btc',
                'order': 'market_cap_desc',
                'per_page': '20',
                'sparkline': 'false',
                'price_change_percentage': '30d'
            })
            
            if data:
                alts_data = [coin for coin in data 
                            if coin['id'] != 'bitcoin' and coin['id'] not in stablecoin_ids][:10]
                
                if alts_data:
                    avg_performance = sum(coin['price_change_percentage_30d_in_currency'] 
                                        for coin in alts_data) / len(alts_data)
                    return avg_performance
        except Exception as e:
            pass
        return None
    
    def _fetch_altcoin_volume_dominance(self):
        try:
            stablecoin_ids = cache_manager.get_stablecoin_ids()
            if stablecoin_ids is None:
                return None
            
            time.sleep(1)
            
            total_volume_usd = 0
            bitcoin_volume_usd = 0
            stablecoin_volume_usd = 0
            altcoin_volume_usd = 0
            page = 1
            per_page = 250
            
            while True:
                data = make_coingecko_request('coins/markets', {
                    'vs_currency': 'usd',
                    'per_page': per_page,
                    'page': page,
                    'price_change_percentage': '24h',
                    'order': 'market_cap_desc'
                })
                
                if data is None:
                    # A partial total would look valid but be wrong
                    logger.warning(f"⚠️ VOLUME DOMINANCE: Page {page} failed, discarding partial total")
                    return None
                    
                for coin in data:
                    if 'total_volume' in coin and coin['total_volume']:
                        coin_volume = float(coin['total_volume'])
                        coin_id = coin.get('id', '')
                        
                        if coin_id == 'bitcoin':
                            bitcoin_volume_usd = coin_volume
                            total_volume_usd += coin_volume
                        elif coin_id in stablecoin_ids:
                            stablecoin_volume_usd += coin_volume
                        else:
                            altcoin_volume_usd += coin_volume
                            total_volume_usd += coin_volume
                
                if len(data) < per_page:
                    break
                    
                page += 1
                time.sleep(0.5)
                
                if page > 100:
                    break
            
            if total_volume_usd <= 0 or bitcoin_volume_usd <= 0:
                return None
                
            total_volume_excluding_stablecoins = bitcoin_volume_usd + altcoin_volume_usd
            altcoin_volume_dominance = (altcoin_volume_usd / total_volume_excluding_stablecoins) * 100
            
            if altcoin_volume_dominance < 0 or altcoin_volume_dominance > 100:
                return None
            
            return round(altcoin_volume_dominance, 2)
            
        except Exception as e:
            return None
    
    def _fetch_fear_greed_index(self):
        response = requests.get(Config.FEAR_GREED_API, timeout=10)
        response.raise_for_status()
        latest = response.json()['data'][0]
        return {
            'value': int(latest['value']),
            'value_classification': latest['value_classification']
        }

def calculate_rsi(prices, period):
    """Relative Strength Index with Wilder's smoothing, or None without enough prices"""
    if len(prices) <= period:
        return None
    
    deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
    gains = [max(delta, 0) for delta in deltas]
    losses = [max(-delta, 0) for delta in deltas]
    
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    
    if avg_loss == 0:
        return 100.0
    return round(100 - (100 / (1 + avg_gain / avg_loss)), 2)

# Create centralized cache instance
centralized_cache = CentralizedCache()

def make_coingecko_request(endpoint, params=None):
    """Call CoinGecko, retrying once. Returns None if both attempts fail."""
    headers = {
        "accept": "application/json",
        "x-cg-demo-api-key": Config.API_KEY
    }
    
    for attempt in range(2):
        # Check API usage limits before making request
        if not cache_manager.track_api_call():
            logger.warning(f"⚠️ COINGECKO: Monthly call limit reached, skipping {endpoint}")
            return None
        
        # Wait for rate limiter to allow the request
        rate_limiter.wait_if_needed()
        
        try:
            response = requests.get(
                f"{Config.COINGECKO_API_URL}{endpoint}",
                headers=headers,
                params=params,
                timeout=10  # Add timeout
            )
            response.raise_for_status()  # Raise exception for bad status codes
            return response.json()
        except requests.RequestException as e:
            logger.warning(f"⚠️ COINGECKO: {endpoint} failed (attempt {attempt + 1}/2): {e}")
            if attempt == 0:
                time.sleep(5)
    
    return None

def get_market_data():
    """Get market data from centralized cache"""
    return centralized_cache.get('market_data')

def get_eth_btc_ratio():
    """Get ETH/BTC ratio from centralized cache"""
    return centralized_cache.get('eth_btc_ratio')

def get_fear_greed_index():
    """Get fear & greed index from centralized cache"""
    return centralized_cache.get('fear_greed')

def get_bitcoin_rsi():
    """Get Bitcoin RSI from centralized cache"""
    return centralized_cache.get('bitcoin_rsi')

def get_btc_monthly_roi():
    """Get BTC monthly ROI from centralized cache"""
    return centralized_cache.get('btc_monthly_roi')

def get_top10_alts_performance():
    """Get top 10 altcoins performance from centralized cache"""
    return centralized_cache.get('top10_alts_performance')

def get_altcoin_volume_dominance():
    """Get altcoin volume dominance from centralized cache"""
    return centralized_cache.get('altcoin_volume_dominance')

def get_altcoin_dominance():
    """Calculate altcoin dominance ratio from market data"""
    try:
        market_data = get_market_data()
        if market_data:
            total_mcap = market_data['total_market_cap']['usd']
            btc_dominance = market_data['market_cap_percentage']['btc']
            
            # Calculate altcoin market cap (exclude Bitcoin)
            altcoin_mcap = total_mcap * (100 - btc_dominance) / 100
            
            # Calculate ratio (altcoin/total)
            ratio = altcoin_mcap / total_mcap
            return ratio
                
    except Exception as e:
        pass
    return None

def is_time_for_pull():
    """Check if it's time for a scheduled data pull based on UTC time"""
    current_utc = datetime.now(timezone.utc)
    current_hour = current_utc.hour
    
    # Check if current hour matches any of our pull times
    if current_hour in Config.PULL_TIMES:
        # Only pull once per hour (avoid multiple pulls in the same hour)
        cache_key = f"pull_completed_{current_utc.strftime('%Y-%m-%d_%H')}"
        if cache_key not in cache_manager.cache:
            logger.info(f"🕐 SCHEDULED PULL: It's {current_hour}:00 UTC - time for data refresh")
            return True
        else:
            logger.info(f"⏭️  PULL SKIPPED: Already completed pull for {current_hour}:00 UTC")
            return False
    
    return False

def mark_pull_completed():
    """Mark that a pull has been completed for the current hour"""
    current_utc = datetime.now(timezone.utc)
    cache_key = f"pull_completed_{current_utc.strftime('%Y-%m-%d_%H')}"
    # Cache for 2 hours to ensure we don't pull again in the same hour
    cache_manager.set(cache_key, True, current_utc)
    logger.info(f"✅ PULL COMPLETED: Marked pull as completed for {current_utc.strftime('%Y-%m-%d %H:00 UTC')}")

def get_next_pull_time():
    """Get the next scheduled pull time"""
    current_utc = datetime.now(timezone.utc)
    current_hour = current_utc.hour
    
    # Find next pull time
    for pull_hour in sorted(Config.PULL_TIMES):
        if pull_hour > current_hour:
            next_pull = current_utc.replace(hour=pull_hour, minute=0, second=0, microsecond=0)
            return next_pull
    
    # If no more pulls today, get first pull tomorrow
    tomorrow = current_utc + timedelta(days=1)
    next_pull = tomorrow.replace(hour=min(Config.PULL_TIMES), minute=0, second=0, microsecond=0)
    return next_pull

def log_api_usage():
    """Log current API usage statistics"""
    usage_stats = cache_manager.get_api_usage_stats()
    logger.info(f"📊 API USAGE: {usage_stats['calls_used']}/{usage_stats['calls_remaining']} calls used this month ({usage_stats['usage_percentage']:.1f}%)")
    
    # Calculate daily average
    days_elapsed = (datetime.now(timezone.utc) - cache_manager.month_start).days + 1
    daily_average = usage_stats['calls_used'] / days_elapsed
    projected_monthly = daily_average * 30
    
    logger.info(f"📈 PROJECTION: {daily_average:.1f} calls/day average, projected {projected_monthly:.0f} calls/month")
    
    if projected_monthly > 8000:
        logger.warning(f"⚠️  WARNING: Projected monthly usage ({projected_monthly:.0f}) exceeds safety limit (8000)")
    else:
        logger.info(f"✅ SAFE: Projected monthly usage ({projected_monthly:.0f}) within safety limit (8000)")

def log_cache_status():
    """Log detailed cache status to help monitor API usage"""
    cache_status = centralized_cache.get_cache_status()
    logger.info("📊 CENTRALIZED CACHE STATUS REPORT:")
    
    # Log basic status
    logger.info(f"   Last refresh: {cache_status['last_refresh']}")
    logger.info(f"   Next refresh: {cache_status['next_scheduled_pull']}")
    
    if cache_status['hours_since_refresh'] is not None:
        logger.info(f"   Time since refresh: {cache_status['hours_since_refresh']} hours")
    
    if cache_status['hours_until_next_pull'] is not None:
        logger.info(f"   Time until next pull: {cache_status['hours_until_next_pull']} hours")
    
    logger.info(f"   Cache hits: {cache_status['cache_hits']}")
    logger.info(f"   Cached functions: {len(cache_status['cached_keys'])}")
    
    # Log each cached key
    for key in cache_status['cached_keys']:
        logger.info(f"     {key}: Available")
    
    # Log next scheduled pull
    next_pull = get_next_pull_time()
    time_until_pull = next_pull - datetime.now(timezone.utc)
    hours_until = time_until_pull.total_seconds() / 3600
    logger.info(f"   Next scheduled pull: {next_pull.strftime('%Y-%m-%d %H:%M UTC')} (in {hours_until:.1f} hours)")

def log_pull_schedule():
    """Log the current pull schedule and next pull time"""
    next_pull = get_next_pull_time()
    time_until_pull = next_pull - datetime.now(timezone.utc)
    hours_until = time_until_pull.total_seconds() / 3600
    
    logger.info(f"🕐 PULL SCHEDULE: Next pull at {next_pull.strftime('%Y-%m-%d %H:%M UTC')} (in {hours_until:.1f} hours)")
    logger.info(f"📅 DAILY PULLS: {Config.PULL_TIMES} UTC ({', '.join([f'{h}:00' for h in Config.PULL_TIMES])})")

def check_health_status():
    """Check the actual health of the system without exposing sensitive data"""
    health_checks = {
        'api_connectivity': False,
        'data_freshness': False,
        'cache_functionality': False,
        'rate_limit_status': False
    }
    
    try:
        # Check API connectivity using cached data instead of fresh API call
        # Only make a fresh API call if we don't have recent cached data
        current_time = datetime.now(timezone.utc)
        cache_has_recent_data = False
        
        if cache_manager.cache['metadata']['last_refresh']:
            time_since_refresh = current_time - cache_manager.cache['metadata']['last_refresh']
            cache_has_recent_data = time_since_refresh.total_seconds() < (2 * 3600)  # 2 hours
        
        if cache_has_recent_data:
            # Use cached data to determine connectivity
            health_checks['api_connectivity'] = True
        else:
            # Only make API call if cache is stale
            #test_response = make_coingecko_request('ping')
            health_checks['api_connectivity'] = False  # Assume connectivity is poor if cache is stale
        
        # Check data freshness (ensure cache has recent data)
        cache_status = centralized_cache.get_cache_status()
        if cache_status['last_refresh'] != "Never":
            # Data is fresh if refreshed within last 13 hours (allowing 1 hour buffer)
            hours_since = cache_status['hours_since_refresh']
            if hours_since is not None:
                health_checks['data_freshness'] = hours_since < 13
        else:
            health_checks['data_freshness'] = False
        
        # Check cache functionality (ensure cache has data)
        health_checks['cache_functionality'] = len(cache_status['cached_keys']) > 0
        
        # Check rate limit status (ensure we're not exceeding limits)
        usage_stats = cache_manager.get_api_usage_stats()
        max_allowed = int(Config.MAX_MONTHLY_API_CALLS * Config.SAFETY_MARGIN)
        health_checks['rate_limit_status'] = usage_stats['calls_used'] < max_allowed
        
        # Determine overall health
        healthy_checks = sum(health_checks.values())
        total_checks = len(health_checks)
        
        if healthy_checks == total_checks:
            return 'healthy', health_checks
        elif healthy_checks >= total_checks * 0.75:  # 75% or more checks pass
            return 'degraded', health_checks
        else:
            return 'unhealthy', health_checks
            
    except Exception as e:
        logger.error(f"❌ HEALTH CHECK ERROR: {str(e)}")
        return 'error', health_checks

@app.route('/')
def index():
    try:
        # Log current status
        logger.info(f"🌐 WEBSITE ACCESS: User accessed website at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        
        # Check if it's time for a scheduled pull
        if is_time_for_pull():
            logger.info("🚀 STARTING SCHEDULED DATA PULL")
            log_api_usage()
            
            preload_cache()
            mark_pull_completed()
        elif centralized_cache.retry_due():
            centralized_cache.retry_failed()
        else:
            logger.info("💾 SERVING CACHED DATA: Using existing centralized cache")
        
        # Log pull schedule
        log_pull_schedule()
        
        # Log detailed cache status
        log_cache_status()
        
        # Any metric is None if it has never been fetched successfully
        market_data = get_market_data()
        bitcoin_rsi = get_bitcoin_rsi()
        altcoin_dominance_ratio = get_altcoin_dominance()
        eth_btc_ratio = get_eth_btc_ratio()
        fear_greed = get_fear_greed_index()
        btc_monthly_roi = get_btc_monthly_roi()
        top10_alts_perf = get_top10_alts_performance()
        altcoin_volume_dominance = get_altcoin_volume_dominance()
        
        bitcoin_dominance = altcoin_market_cap = None
        if market_data:
            bitcoin_dominance = market_data['market_cap_percentage']['btc']
            altcoin_market_cap = market_data['total_market_cap']['usd'] * (100 - bitcoin_dominance) / 100
        
        # Alt season requires every condition; a missing metric never counts as met
        conditions = {
            'bitcoin_dominance': bitcoin_dominance is not None and bitcoin_dominance < 45,
            'eth_btc_ratio': eth_btc_ratio is not None and eth_btc_ratio > 0.07,
            'fear_greed': fear_greed is not None and fear_greed['value'] > 65,
            'btc_monthly_roi': btc_monthly_roi is not None and btc_monthly_roi < 0,
            'top10_alts_perf': top10_alts_perf is not None and top10_alts_perf > 10,
            'volume_dominance': altcoin_volume_dominance is not None and altcoin_volume_dominance > 60
        }
        is_alt_season = all(conditions.values())
        
        # Add cache metadata
        cache_status = centralized_cache.get_cache_status()
        # Add scheduled pull information
        cache_status.update({
            'next_scheduled_pull': get_next_pull_time().strftime("%Y-%m-%d %H:%M UTC"),
            'pull_schedule': f"{', '.join([f'{h}:00' for h in Config.PULL_TIMES])} UTC"
        })
        
        # Add minutes_until_refresh for the template
        next_pull = get_next_pull_time()
        time_until_pull = next_pull - datetime.now(timezone.utc)
        minutes_until_pull = int(time_until_pull.total_seconds() / 60)
        cache_status['minutes_until_refresh'] = minutes_until_pull
        
        # Add API usage statistics
        api_usage = cache_manager.get_api_usage_stats()
        
        # Log successful page render
        logger.info(f"✅ PAGE RENDERED: Successfully rendered page with alt season status: {is_alt_season}")
        
        return render_template('index.html',
                             bitcoin_dominance=bitcoin_dominance,
                             altcoin_market_cap=altcoin_market_cap,
                             eth_btc_ratio=eth_btc_ratio,
                             fear_greed=fear_greed,
                             conditions=conditions,
                             is_alt_season=is_alt_season,
                             bitcoin_rsi=bitcoin_rsi,
                             altcoin_dominance_ratio=altcoin_dominance_ratio,
                             btc_monthly_roi=btc_monthly_roi,
                             top10_alts_perf=top10_alts_perf,
                             volume_dominance=altcoin_volume_dominance,
                             last_updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                             cache_status=cache_status,
                             api_usage=api_usage,
                             google_analytics_id=Config.GOOGLE_ANALYTICS_ID)
    except Exception as e:
        logger.error(f"❌ PAGE ERROR: {str(e)}")
        return render_template('error.html', error=str(e)), 500

@app.template_filter('number_format')
def number_format_filter(value):
    return "{:,.2f}".format(float(value))

@app.template_filter('metric')
def metric_filter(value, fmt):
    """Format a metric, or N/A when it is unavailable"""
    return 'N/A' if value is None else fmt.format(value)

@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static', 'images'),
                             'icon.svg', mimetype='image/svg+xml')

@app.route('/changelog')
def changelog():
    return render_template('changelog.html',
                          google_analytics_id=Config.GOOGLE_ANALYTICS_ID)

# Add this route specifically for PythonAnywhere
@app.route('/static/<path:filename>')
def custom_static(filename):
    return send_from_directory('static', filename)

@app.route('/static/images/icon.svg')
def serve_icon():
    return send_from_directory('static/images', 'icon.svg', mimetype='image/svg+xml')

@app.route('/robots.txt')
def robots():
    return send_from_directory('static', 'robots.txt', mimetype='text/plain')

@app.route('/sitemap.xml')
def sitemap():
    return send_from_directory('static', 'sitemap.xml', mimetype='application/xml')

@app.route('/manifest.json')
def manifest():
    return send_from_directory('static', 'manifest.json', mimetype='application/json')

@app.route('/status')
def status():
    """Status endpoint for monitoring on PythonAnywhere"""
    try:
        current_utc = datetime.now(timezone.utc)
        next_pull = get_next_pull_time()
        time_until_pull = next_pull - current_utc
        hours_until = time_until_pull.total_seconds() / 3600
        
        # Get API usage stats
        api_usage = cache_manager.get_api_usage_stats()
        
        # Calculate daily average and projection
        days_elapsed = (current_utc - cache_manager.month_start).days + 1
        daily_average = api_usage['calls_used'] / days_elapsed
        projected_monthly = daily_average * 30
        
        # Check if it's time for a pull
        should_pull = is_time_for_pull()
        
        # Perform actual health check
        health_status, health_details = check_health_status()
        
        # Get centralized cache status
        cache_status = centralized_cache.get_cache_status()
        
        status_data = {
            'timestamp': current_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            'status': health_status,
            'health_checks': {
                'api_connectivity': health_details['api_connectivity'],
                'data_freshness': health_details['data_freshness'],
                'cache_functionality': health_details['cache_functionality'],
                'rate_limit_status': health_details['rate_limit_status']
            },
            'pull_schedule': {
                'daily_times': Config.PULL_TIMES,
                'next_pull': next_pull.strftime("%Y-%m-%d %H:%M UTC"),
                'hours_until_next': round(hours_until, 2),
                'should_pull_now': should_pull,
                'pull_times_formatted': f"{', '.join([f'{h}:00' for h in Config.PULL_TIMES])} UTC"
            },
            'cache': {
                'last_refresh': cache_status['last_refresh'],
                'next_refresh': cache_status['next_scheduled_pull'],
                'cache_hits': cache_status['cache_hits'],
                'cached_keys': cache_status['cached_keys'],
                'failed_metrics': cache_status['failed_metrics'],
                'hours_since_refresh': cache_status['hours_since_refresh'],
                'hours_until_refresh': cache_status['hours_until_next_pull']
            },
            'api_usage': {
                'calls_used': api_usage['calls_used'],
                'calls_remaining': api_usage['calls_remaining'],
                'month_start': api_usage['month_start'],
                'usage_percentage': round(api_usage['usage_percentage'], 1),
                'daily_average': round(daily_average, 1),
                'projected_monthly': round(projected_monthly, 0),
                'safety_status': 'safe' if projected_monthly <= 8000 else 'warning'
            },
            'configuration': {
                'cache_timeout_minutes': Config.CACHE_TIMEOUT,
                'cache_cleanup_age_minutes': Config.CACHE_CLEANUP_AGE,
                'max_requests_per_minute': Config.MAX_REQUESTS_PER_MINUTE,
                'max_monthly_calls': Config.MAX_MONTHLY_API_CALLS,
                'safety_margin': Config.SAFETY_MARGIN
            }
        }
        
        # Log status check with health status
        logger.info(f"📊 STATUS CHECK: Status endpoint accessed at {current_utc.strftime('%Y-%m-%d %H:%M:%S UTC')} - Health: {health_status}")
        
        return jsonify(status_data)
        
    except Exception as e:
        logger.error(f"❌ STATUS ERROR: {str(e)}")
        return jsonify({
            'timestamp': datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            'status': 'error',
            'error': 'Internal server error'  # Don't expose actual error details
        }), 500

if __name__ == '__main__':
    # Log startup information
    logger.info("🚀 APPLICATION STARTING: Alt Season Dashboard")
    logger.info(f"📅 PULL SCHEDULE: {Config.PULL_TIMES} UTC ({', '.join([f'{h}:00' for h in Config.PULL_TIMES])})")
    logger.info(f"⏰ CACHE TIMEOUT: {Config.CACHE_TIMEOUT} minutes ({Config.CACHE_TIMEOUT/60:.1f} hours)")
    logger.info(f"🔧 API RATE LIMIT: {Config.MAX_REQUESTS_PER_MINUTE} calls/minute")
    logger.info(f"📊 MONTHLY LIMIT: {Config.MAX_MONTHLY_API_CALLS} calls (safety: {int(Config.MAX_MONTHLY_API_CALLS * Config.SAFETY_MARGIN)})")
    
    # Pre-load cache on startup
    logger.info("🔄 PRE-LOADING CACHE: Fetching initial data...")
    preload_cache()
    
    # Log initial status
    log_pull_schedule()
    log_api_usage()
    log_cache_status()
    
    # Development - run on local network
    logger.info("🌐 STARTING DEVELOPMENT SERVER: http://0.0.0.0:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
else:
    # Production - pre-load cache when app starts
    logger.info("🚀 PRODUCTION STARTUP: Alt Season Dashboard")
    logger.info(f"📅 PULL SCHEDULE: {Config.PULL_TIMES} UTC ({', '.join([f'{h}:00' for h in Config.PULL_TIMES])})")
    logger.info(f"⏰ CACHE TIMEOUT: {Config.CACHE_TIMEOUT} minutes ({Config.CACHE_TIMEOUT/60:.1f} hours)")
    
    # Pre-load cache when app starts
    logger.info("🔄 PRE-LOADING CACHE: Fetching initial data...")
    preload_cache()
    
    # Log initial status
    log_pull_schedule()
    log_api_usage()
    log_cache_status()
    
    # Production
    gunicorn_logger = logging.getLogger('gunicorn.error')
    app.logger.handlers = gunicorn_logger.handlers
    app.logger.setLevel(gunicorn_logger.level)
