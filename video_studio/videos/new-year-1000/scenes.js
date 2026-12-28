const VIDEO={look:'season',type:'numbers',dark:['lesson']},R=DATA.rows,S0='Jan 1 to Dec 28, 2026 · Data: CoinGecko',nameAt=n=>wordT(n==='Dogecoin'?'Dogecoin?':n==='Zcash'?'Zcash':n+(n==='Hyperliquid'||n==='Ethereum'||n==='Solana'||n==='XRP'?'?':''));
const SCENES={
hook(t,L){src(S0);const w=wordT('$551'),p=eio(pr(t,segT('hook',1)-.1,w-segT('hook',1)+.5));head('$1,000 in Bitcoin','on New Year’s Day',1,{size:96});
 const v=lerp(1000,R[0].v,p);coin(516,830,lerp(200,200*Math.sqrt(R[0].v/1000),p),Math.sin(t*1.5)*.08);T(money(v),516,1210,220,{al:'center'});if(p>0)tag('Down 45%',516,1310,52,{al:'center',a:p})},
bars(t){chart(t)},win(t){chart(t)},
lesson(t,L){src(S0);head('Obvious now.','Not in January.',eo(pr(L,.05,.3)),{y:420,size:120});const p=eo(pr(L,.4,.5));T('Of these 8 big coins',80,760,46,{w:600,a:p});[['5','lost 45% to 60%',SZ.orange],['1','went nowhere',SZ.violet],['2','went up',SZ.green]].forEach(([n,s,c],i)=>{const a=eo(pr(L,.5+i*.25,.35)),y=880+i*140;if(a>0)panel(80,y-86,30,104,c);T(n,144,y,116,{a});T(s,250,y,60,{f:'sans',a,w:800})})},
end(t,L){endCard('Your pick','for 2027?',t,L,{size:140,small:['Not financial advice. Eight large coins, picked by us.','Data: CoinGecko, Jan 1 to Dec 28, 2026']})}};
function chart(t){src(S0);const won=t>segT('win',0)-.12;head(won?'Two paid off':'$1,000 became…','',1,{size:104,y:356});
 const zt=segT('win',1),z=eio(pr(t,wordT('Hyperliquid?')-.2,.7)),z1=eio(pr(t,zt-.2,.6)),max=lerp(lerp(1300,1900,z1),3300,z),x0=330,bw=622,y0=500;
 const X=x0+bw*1000/max;g.save();g.setLineDash([14,10]);path([[X,y0-14],[X,y0+8*96+8]],INK,5);g.restore();T('Started at $1,000',cl(X,0,800),y0-30,30,{w:600,al:'center',c:C.sub});
 bars(R.map((r,i)=>{const s=i===0?-9:wordT(['','Ethereum?','Solana?','XRP?','Dogecoin?','Tron','Zcash','Hyperliquid?'][i])-.1;return {n:r.n,v:r.v,l:money(r.v),c:i?INK:SZ.orange,a:eo(pr(t,s,.25)),p:pr(t,s,.65)}}),{y0,rh:96,max,bw,x0})}
