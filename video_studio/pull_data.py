#!/usr/bin/env python3
"""Pulls today's market numbers into out/today.json and prints a summary with story leads.
No API key needed. CoinGecko allows only a few calls a minute, so do not loop this."""
import json,os,time,urllib.request,urllib.error,datetime as D,statistics as S
R=os.path.dirname(os.path.abspath(__file__));os.makedirs(R+'/out',exist_ok=True)
CG='https://api.coingecko.com/api/v3/'
# Not altcoins: stablecoins, wrapped or staked coins, tokenized funds, credit and gold. Reviewed by hand; extend when a new one appears.
NOT_ALTS=set('''tether usd-coin usds ethena-usde dai ripple-usd global-dollar paypal-usd usd1-wlfi united-stables falcon-finance open-usd usdd bfusd usdgo sofiusd gho usual-usd euro-coin true-usd
societe-generale-forge-eurcv figure-heloc hashnote-usyc blackrock-usd-institutional-digital-liquidity-fund spiko-amundi-overnight-swap-fund-eur ondo-us-dollar-yield
superstate-short-duration-us-government-securities-fund-ustb janus-henderson-anemoy-aaa-clo-fund eutbl tether-gold pax-gold wrapped-bitcoin staked-ether wrapped-steth weth coinbase-wrapped-btc wrapped-eeth'''.split())
def get(u,tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'accept':'application/json','user-agent':'video-studio'}),timeout=30) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code!=429 or i==tries-1: raise
            time.sleep(15*(i+1))
def main():
    m=get(CG+'coins/markets?vs_currency=usd&order=market_cap_desc&per_page=120&price_change_percentage=24h,7d,30d,1y');gl=get(CG+'global')['data'];tr=get(CG+'search/trending');f=get('https://api.alternative.me/fng/?limit=0')['data']
    p=lambda c,k:c.get(f'price_change_percentage_{k}_in_currency');btc=next(c for c in m if c['id']=='bitcoin');eth=next(c for c in m if c['id']=='ethereum')
    alts=[c for c in m if c['id'] not in NOT_ALTS and c['id']!='bitcoin' and p(c,'30d') is not None and p(c,'7d') is not None][:50]
    sus=[c['id'] for c in alts if abs(p(c,'30d'))<2.5 and abs(p(c,'7d'))<1.2 or any(x in (c['id']+c['name']).lower() for x in('usd','eur','gold','wrapped','staked','fund','treasury'))]
    n=len(alts);cmp=lambda k:dict(btc=round(p(btc,k),2),beat_btc=sum(p(c,k)>p(btc,k) for c in alts),up=sum(p(c,k)>0 for c in alts),median_alt=round(S.median(p(c,k) for c in alts),2),best=[(c['symbol'].upper(),round(p(c,k),1)) for c in sorted(alts,key=lambda c:-p(c,k))[:5]],worst=[(c['symbol'].upper(),round(p(c,k),1)) for c in sorted(alts,key=lambda c:p(c,k))[:5]])
    s=sorted((D.datetime.fromtimestamp(int(x['timestamp']),D.timezone.utc).date(),int(x['value']),x['value_classification']) for x in f);last=s[-1];run=0
    for d,v,c in reversed(s):
        if c!=last[2]: break
        run+=1
    out=dict(as_of=btc['last_updated'],btc_price=btc['current_price'],eth_btc=round(eth['current_price']/btc['current_price'],5),btc_dominance=round(gl['market_cap_percentage']['btc'],2),
        fear_greed=dict(value=last[1],label=last[2],streak_days=run,week_ago=s[-8][1],month_ago=s[-31][1]),alts_counted=n,d7=cmp('7d'),d30=cmp('30d'),
        alt_season_signals={'btc_dominance_under_45':gl['market_cap_percentage']['btc']<45,'eth_btc_over_0.07':eth['current_price']/btc['current_price']>.07,'fear_greed_over_65':last[1]>65},
        trending=[c['item']['name'] for c in tr['coins']],coins=[dict(id=c['id'],s=c['symbol'].upper(),n=c['name'],price=c['current_price'],d1=p(c,'24h'),d7=p(c,'7d'),d30=p(c,'30d'),y1=p(c,'1y')) for c in [btc]+alts])
    json.dump(out,open(R+'/out/today.json','w'),ensure_ascii=False,indent=1);print(json.dumps({k:v for k,v in out.items() if k!='coins'},ensure_ascii=False,indent=1))
    if sus: print('\nCHECK BY HAND, may not be altcoins (add to NOT_ALTS if so):',sus)
if __name__=='__main__': main()
