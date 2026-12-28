// Animated logo: writes fr/0000.jpg and up. Run by make.sh.
const {Iso,r,o,bars,arc,S,K,W}=require('./iso.js'),{parts}=require('./logo.js'),fs=require('fs'),{chromium}=require('playwright');
// START=background color the animation opens on; it always bursts into violet.
const START=process.env.START||S[0],FPS=30,DUR=3.5,N=Math.round(FPS*DUR),Wd=1080,Ht=1920,CY=850,U=330;
const cl=x=>Math.min(1,Math.max(0,x)),seg=(t,a,d)=>cl((t-a)/d),out=x=>1-(1-x)**3,back=x=>{const c=1.7;return 1+(c+1)*(x-1)**3+c*(x-1)**2},f=n=>(+n).toFixed(1);
const b64=f=>fs.readFileSync(f).toString('base64'),F=(process.env.FONTS||__dirname+'/../../fonts').replace(/\/?$/,'/');
const T={land:.42,chain:.72,alt:[.95,1.07,1.19],bars:1.34,wave:[1.62,1.78],name:1.88,url:2.12};
function frame(t){let s='';
 [5,4,3,2,1,0].forEach((c,i)=>{const p=seg(t,T.land+[.02,.045,.17,.29,.41,.53][i],.75);if(p>0)s+=o(540,CY,out(p)*1500,S[c])});
 const lk=out(seg(t,T.chain,.34)),std=[W,START===S[5]&&t<T.land+.05?S[4]:S[5],K];
 if(lk>0){s+=r(540-540*lk,CY+34,1080*lk,50,K);const d=(1-lk)*420;s+=new Iso(66-d,CY+59,112).box(-.5,-.5,-.5,1,1,1,std)+new Iso(1014+d,CY+59,112).box(-.5,-.5,-.5,1,1,1,std)}
 const fall=seg(t,0,T.land),y=CY-(1-fall*fall)*1600,hop=(a,k)=>t>a?Math.exp(-(t-a)*10)*Math.cos((t-a)*26)*k:0,sq=hop(T.land,.13);
 const face=parts(362,205,205,K).map((p,i)=>{const q=seg(t,T.alt[i],.16);return q>0?`<g opacity="${cl(q*3)}" transform="translate(205 205) scale(${1+(1-out(q))*.9}) translate(-205 -205)">${p}</g>`:''}).join('');
 const g=[0,1,2,3].map(i=>out(seg(t,T.bars+i*.08,.28))),q=[85,155,230,310].map((h,i)=>r(47+i*82,362-h*g[i],62,h*g[i],S[0])).join('');
 const i=new Iso(540,y,U);
 const base=CY+U;s+=`<g transform="translate(540 ${base}) scale(${1+sq} ${1-sq}) translate(-540 ${-base})">${i.box(-.5,-.5,-.5,1,1,1,std,face,q)}</g>`;
 const top=CY-U-14;[[104,54,K],[198,54,W]].forEach(([R,w,c],j)=>{const p=seg(t,T.wave[j],.3);if(p>0){const pulse=t>2.25&&t<3.15?1+.05*Math.max(0,Math.sin((t-2.25)*7)):1;s+=`<g opacity="${cl(p*3)}" transform="translate(540 ${top}) scale(${back(p)*pulse}) translate(-540 ${-top})">${arc(R,w,c,540,top)}</g>`}});
 const a=out(seg(t,T.name,.4)),b=out(seg(t,T.url,.4));
 s+=`<g opacity="${a}" transform="translate(0 ${(1-a)*50})"><text x="540" y="1410" text-anchor="middle" font-family="B" font-weight="900" font-size="112" letter-spacing="-2.5" fill="${K}">The Alt Signal</text></g><g opacity="${b}" transform="translate(0 ${(1-b)*30})"><text x="540" y="1492" text-anchor="middle" font-family="L" font-weight="600" font-size="46" fill="${K}">thealtsignal.com</text></g>`;
 return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${Wd} ${Ht}" width="${Wd}" height="${Ht}" style="display:block"><rect width="${Wd}" height="${Ht}" fill="${START}"/>${s}</svg>`}
(async()=>{fs.rmSync('fr',{recursive:true,force:true});fs.mkdirSync('fr');const b=await chromium.launch(),J=[...Array(N).keys()];
await Promise.all([0,1,2,3].map(async w=>{const p=await b.newPage({viewport:{width:Wd,height:Ht}});await p.setContent(`<style>@font-face{font-family:B;font-weight:400 900;src:url(data:font/woff2;base64,${b64(F+'besley.woff2')})}@font-face{font-family:L;font-weight:100 900;src:url(data:font/woff2;base64,${b64(F+'libre-franklin.woff2')})}body{margin:0}</style><p style="font:900 9px B">a</p><p style="font:600 9px L">a</p><div id="x"></div>`);await p.evaluate(()=>document.fonts.ready);await p.evaluate(()=>document.querySelectorAll('p').forEach(e=>e.remove()));
for(let i=w;i<J.length;i+=4){await p.evaluate(h=>{document.getElementById('x').innerHTML=h},frame(J[i]/FPS));await p.screenshot({path:`fr/${String(J[i]).padStart(4,'0')}.jpg`,type:'jpeg',quality:96})}}));await b.close()})()
