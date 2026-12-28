// Draws the website's copies of the logo: node site.js  (run it again if logo.js changes)
//   app/static/images/  icons for browser tabs, phones and search results
//   app/assets/         see-through marks for the share image (app/og_image.py)
//   app/templates/_mark.html  the mark in the page header and footer, colored by site.css
const fs=require('fs'),{chromium}=require('playwright'),{Iso,bars,arc,svg,r,S,K,W}=require('./iso.js'),{parts,logo}=require('./logo.js');
const APP=__dirname+'/../../../app/',alt=c=>parts(362,205,205,c).join('');
// The cube with its signal, without the chain: for small places. Colors: top, left, right, letters, bars, near and far wave.
const mark=([t,l,R,a,b,n,f])=>new Iso(540,662,364).box(-.5,-.5,-.5,1,1,1,[t,l,R],alt(a),bars(b))+arc(104,52,n,540,318)+arc(198,52,f,540,318);
const VIEW='218 92 644 938',box=(v,body,extra='')=>`<svg xmlns="http://www.w3.org/2000/svg" viewBox="${v}"${extra}>${body}</svg>`;
// Browser tabs: too small for letters, so only the cube and its bars, a little bolder.
const tabBars=[120,205,310].map((h,i)=>r(52+i*110,370-h,86,h,S[0])).join('');
const tab=box('0 0 1080 1080',r(0,0,1080,1080,S[0])+new Iso(540,540,500).box(-.5,-.5,-.5,1,1,1,[W,S[5],K],'',tabBars));
// Android trims icons to a circle: everything that matters has to sit in the middle 80%.
const mask=box('-150 -120 1380 1380',r(-150,-120,1380,1380,S[0])+r(-150,700,1380,48,K)+logo(S[0]).replace(/^<svg[^>]*><rect[^>]*>/,'').replace('</svg>',''));
const ico=p=>{const h=Buffer.alloc(6+16*p.length);h.writeUInt16LE(1,2);h.writeUInt16LE(p.length,4);let at=h.length;p.forEach(([s,b],i)=>{const o=6+16*i;h[o]=h[o+1]=s;h.writeUInt16LE(1,o+4);h.writeUInt16LE(32,o+6);h.writeUInt32LE(b.length,o+8);h.writeUInt32LE(at,o+12);at+=b.length});return Buffer.concat([h,...p.map(q=>q[1])])};
(async()=>{const br=await chromium.launch(),pg=await br.newPage();
 const png=async(s,w,h=w)=>{await pg.setViewportSize({width:w,height:h});await pg.setContent(`<style>*{margin:0}svg{display:block;width:${w}px;height:${h}px}</style>${s}`);return pg.screenshot({omitBackground:true})};
 const img=(n,b)=>fs.writeFileSync(APP+'static/images/'+n,b),full=logo(S[0]);
 img('icon.svg',full);img('icon-512.png',await png(full,512));img('icon-192.png',await png(full,192));img('apple-touch-icon.png',await png(full,180));img('icon-maskable-512.png',await png(mask,512));
 img('favicon-32.png',await png(tab,32));img('favicon.ico',ico([[16,await png(tab,16)],[32,await png(tab,32)],[48,await png(tab,48)]]));
 // The bars are holes, so the share image's color shows through them.
 const holes=`<mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="1080" height="1080">${mark([W,W,W,W,'#000',W,W])}</mask>`;
 for(const [n,left] of [['mark',S[5]],['mark-yellow',S[4]]])fs.writeFileSync(APP+`assets/${n}.png`,await png(box(VIEW,holes+`<g mask="url(#m)">${mark([W,left,K,K,K,K,W])}</g>`),322,469));
 await br.close();
 const v=['top','left','right','letters','bars','near','far'].map(n=>`var(--mark-${n})`);
 fs.writeFileSync(APP+'templates/_mark.html',`{#- Drawn by video_studio/brand/source/site.js. The colors are set in site.css. -#}\n<svg class="mark" viewBox="${VIEW}" aria-hidden="true"><g id="mark">${mark(v)}</g></svg>`);
})();
