#!/usr/bin/env python3
"""Pulls today's market numbers into out/today.json and prints a summary with story leads.

Everything about alt season is measured by the website's own code (app/indicators.py and app/sources.py,
newest version on main), so a video can't disagree with thealtsignal.com. "site" holds the numbers the
website is showing right now: quote those. No API key needed, but CoinGecko allows only a few calls a
minute without one, so this takes 1 to 5 minutes. Do not loop it."""
import datetime as D, html, importlib, json, logging, os, re, statistics as S, subprocess, sys, time, types, urllib.error, urllib.parse, urllib.request
R = os.path.dirname(os.path.abspath(__file__))
SITE = 'https://www.thealtsignal.com/'
CG = 'https://api.coingecko.com/api/v3/'
CHANGES = {'d1': '24h', 'd7': '7d', 'd30': '30d', 'y1': '1y'}

def fetch(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'accept': '*/*', 'user-agent': 'video-studio'}), timeout=30) as r: return r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1: raise
            wait = min(int(e.headers.get('Retry-After') or 30) + 1, 90)
            print(f'CoinGecko asks us to wait {wait}s', file=sys.stderr, flush=True); time.sleep(wait)

class Client:
    """Stands in for the website's CoinGecko client. Also asks for the 24h, 7d and 1y changes, and keeps every coin."""
    def __init__(self): self.raw = {}
    def get(self, endpoint, params=None):
        params = dict(params or {})
        if 'price_change_percentage' in params: params['price_change_percentage'] = ','.join(CHANGES.values())
        data = json.loads(fetch(CG + endpoint + ('?' + urllib.parse.urlencode(params) if params else '')))
        if 'price_change_percentage' in params: self.raw.update({c['id']: c for c in data if c['id'] not in self.raw})
        return data

def site_code(newest=True):
    """The website's indicators and sources modules: from main on GitHub, or from this copy of the repository."""
    folder, names = os.path.join(R, '..', 'app'), ('indicators', 'sources', 'coingecko')
    if newest:
        try:
            git = lambda *a: subprocess.run(['git', '-C', R, *a], check=True, capture_output=True, timeout=60).stdout
            git('fetch', '-q', 'origin', 'main'); files = {n: git('show', f'FETCH_HEAD:app/{n}.py') for n in names}
            folder = R + '/.cache/site'; os.makedirs(folder, exist_ok=True)
            for n, code in files.items(): open(f'{folder}/{n}.py', 'wb').write(code)
        except (subprocess.SubprocessError, OSError): print('NOTE: could not get the newest formulas from main; using this copy of the repository.', file=sys.stderr)
    # A bare package, so that app/__init__.py (Flask) isn't needed.
    package = types.ModuleType('site_app'); package.__path__ = [folder]
    for n in [m for m in sys.modules if m.split('.')[0] == 'site_app']: del sys.modules[n]
    sys.modules['site_app'] = package; importlib.invalidate_caches()
    return tuple(importlib.import_module('site_app.' + n) for n in ('indicators', 'sources'))

def read_site(page):
    """What the home page is showing: the verdict, the five signals, the other numbers and when they were updated."""
    clean = lambda s: ' '.join(html.unescape(re.sub(r'<[^>]+>', '', s)).split())
    one = lambda p, s=page: (lambda m: clean(m[1]) if m else None)(re.search(p, s, re.S))
    signals = {}
    for li in re.findall(r'<li class="(?:on)?">(.*?)</li>', page, re.S):
        name = one(r'<h3>(.*?)</h3>', li)
        if name: signals[name] = dict(shown=one(r'<strong>(.*?)</strong>', li), on=one(r'<b>(On|Off)</b>', li) == 'On', status=one(r'</strong>\s*<span>(.*?)</span>', li))
    other = {clean(a): clean(b) for a, b in re.findall(r'<dt>(.*?)</dt>(?:(?!<dt>).)*?<dd class="figure">(.*?)</dd>', page, re.S)}
    return dict(answer=one(r'class="answer">(.*?)</p>'), tally=one(r'class="tally">(.*?)</p>'), updated=one(r'(Updated [^.]*?UTC)\.'),
                altcoins=one(r'<figcaption.*?<h2>(.*?)</h2>'), signals=signals, other=other)

def main():
    os.makedirs(R + '/out', exist_ok=True); logging.basicConfig(level=logging.WARNING)
    indicators, sources = site_code(); client = Client(); pull = sources.MarketSources(client, 'https://api.alternative.me/fng/')
    fng = json.loads(fetch('https://api.alternative.me/fng/?limit=0'))['data']
    data = dict(top_coins=pull.top_coins(), pegged=pull.pegged_assets(), fear_greed=dict(value=int(fng[0]['value']), classification=fng[0]['value_classification']))
    coins = client.raw; btc, eth = coins['bitcoin'], coins['ethereum']; data['eth_btc'] = eth['current_price'] / btc['current_price']
    data['global'] = pull.global_market(); trending = client.get('search/trending')['coins']
    v = indicators.derive(data); rows = indicators.evaluate(v)
    if v['alt_performance'] is None: sys.exit('CoinGecko did not return enough data to compare the altcoins. Try again in a few minutes.')
    try: site = read_site(fetch(SITE))
    except (OSError, ValueError) as e: site = None; print(f'NOTE: could not read {SITE} ({e}). Use "signals" instead of "site".', file=sys.stderr)

    # The same 50 altcoins as the chart on the website, largest first.
    top = {a['symbol'] + a['name'] for a in v['alt_performance']}
    alts = [c for c in coins.values() if c['id'] not in set(data['pegged']['ids']) and (c['symbol'] or '').upper() + c['name'] in top][:len(v['alt_performance'])]
    p = lambda c, k: c.get(f'price_change_percentage_{CHANGES[k]}_in_currency')
    def compare(k):
        have = [c for c in alts if p(c, k) is not None]; rank = sorted(have, key=lambda c: -p(c, k)); show = lambda cs: [(c['symbol'].upper(), round(p(c, k), 1)) for c in cs]
        return dict(btc=round(p(btc, k), 2), counted=len(have), beat_btc=sum(p(c, k) > p(btc, k) for c in have), up=sum(p(c, k) > 0 for c in have), median_alt=round(S.median(p(c, k) for c in have), 2), best=show(rank[:5]), worst=show(rank[:-6:-1]))
    days = sorted((D.datetime.fromtimestamp(int(x['timestamp']), D.timezone.utc).date(), int(x['value']), x['value_classification']) for x in fng); last = days[-1]
    streak = next((i for i, d in enumerate(reversed(days)) if d[2] != last[2]), len(days))
    out = dict(as_of=btc['last_updated'], site=site, alt_season=indicators.is_alt_season(rows),
        signals={r['label']: dict(value=r['display'], target=r['target'], on=r['met']) for r in rows},
        btc_price=btc['current_price'], altcoin_total_usd_bn=round(v['altcoin_market_cap'] / 1e9, 1), btc_dominance_with_stablecoins=round(v['btc_dominance_standard'], 1) if v['btc_dominance_standard'] else None,
        fear_greed=dict(value=last[1], label=last[2], streak_days=streak, week_ago=days[-8][1], month_ago=days[-31][1]), d7=compare('d7'), d30=compare('d30'),
        trending=[c['item']['name'] for c in trending],
        coins=[dict(id=c['id'], s=c['symbol'].upper(), n=c['name'], price=c['current_price'], **{k: p(c, k) for k in CHANGES}) for c in [btc] + alts])
    json.dump(out, open(R + '/out/today.json', 'w'), ensure_ascii=False, indent=1); print(json.dumps({k: x for k, x in out.items() if k != 'coins'}, ensure_ascii=False, indent=1))
    odd = [c['id'] for c in alts if abs(p(c, 'd30') or 0) < 2.5 and abs(p(c, 'd7') or 0) < 1.2 or any(x in (c['id'] + c['name']).lower() for x in ('usd', 'eur', 'gold', 'wrapped', 'staked', 'fund', 'treasury'))]
    if odd: print('\nCHECK BY HAND before naming these as altcoins (the website counts them):', odd)
    for r in rows if site else []:
        s = site['signals'].get(r['label'])
        if not s: print(f'\nWARNING: "{r["label"]}" is missing from the website. Tell the owner; pull_data.py may need an update.')
        elif s['on'] != bool(r['met']): print(f'\nWARNING: "{r["label"]}" is {"on" if s["on"] else "off"} on the website but {"on" if r["met"] else "off"} now ({r["display"]}). The website updates twice a day. Do not build a video on this signal today.')
if __name__ == '__main__': main()
