// Shared bits for the second batch. Unlike the first four, every style here has its own character shapes, layout and lettering.
const MORE={};let G=g;
const pl=(pts,o={})=>wob(curve(pts,!o.open),o.amp??2.2,o.freq??60,sd(),!o.open);
const fil=(p,c,a=1)=>{G.save();G.globalAlpha*=a;G.fillStyle=c;trace(G,p);G.fill();G.restore()};
const ink=(p,w,c,o={})=>{G.fillStyle=c;trace(G,ribbon(p,w,sd(),{taper:.5,vary:.35,...o}));G.fill()};
const ln=(pts,w,c,o={})=>ink(pl(pts,{open:1,...o}),w*scaleNow(),c,o);
// filled shape with an outline
const sh=(pts,c,w,lc,o={})=>{const p=pl(pts,o);if(c)fil(p,c,o.a);if(w)ink(loop(p,14,uid),w*scaleNow(),lc,{taper:.3,...o});return p};
const rect=(x,y,w,h)=>[[x,y,1],[x+w,y,1],[x+w,y+h,1],[x,y+h,1]];
const inside=(p,f)=>{G.save();trace(G,p);G.clip();f();G.restore()};
const spiral=(x,y,r,turns=2,a0=0,dir=1)=>[...Array(Math.round(turns*9))].map((_,i,A)=>{const t=i/A.length,a=a0+dir*t*turns*6.283;return [x+Math.cos(a)*r*(1-t*.9),y+Math.sin(a)*r*(1-t*.9)]});
// loopy scribble around an ellipse, like hair drawn without lifting the pen
const loops=(x,y,rx,ry,n,r,a0=0,a1=6.283)=>[...Array(n*7)].map((_,i,A)=>{const t=i/(A.length-1),a=a0+(a1-a0)*t,b=t*n*6.283;return [x+Math.cos(a)*rx+Math.cos(b)*r*(1+.25*hsh(i,3)),y+Math.sin(a)*ry+Math.sin(b)*r*(1+.25*hsh(i,5))]});
const zig=(x0,x1,y,h,n)=>[...Array(n+1)].map((_,i)=>[lerp(x0,x1,i/n),y+(i%2?h:0),1]);
function makeGrain(size,keep,soft=.6){gg.clearRect(0,0,W,H);const t=canvas(Math.ceil(W/size),Math.ceil(H/size)),x=t.getContext('2d'),d=x.createImageData(t.width,t.height),a=d.data;let s=9191;const r=()=>(s=(s*16807)%2147483647)/2147483647;for(let i=3;i<a.length;i+=4){const v=r();a[i]=v>keep?255*Math.min(1,(v-keep)/(1-keep)*2.2):0}x.putImageData(d,0,0);gg.imageSmoothingEnabled=true;gg.filter=`blur(${soft}px)`;gg.drawImage(t,0,0,W,H);gg.filter='none'}
const flood=(c)=>{G.fillStyle=c;G.fillRect(0,0,W,H)};
const mottle=(n,cols,a,r0,r1,s=5)=>{for(let i=0;i<n;i++){const x=(hsh(i,s)*.5+.5)*W,y=(hsh(i,s+1)*.5+.5)*H,r=lerp(r0,r1,hsh(i,s+2)*.5+.5),h=G.createRadialGradient(x,y,0,x,y,r);const c=hex(cols[i%cols.length]).join(',');h.addColorStop(0,`rgba(${c},${a})`);h.addColorStop(1,`rgba(${c},0)`);G.fillStyle=h;G.fillRect(x-r,y-r,2*r,2*r)}};
// lettering: each style passes its own way to draw one stroke
const word=(s,x,y,z,w,fn,o={})=>{P={warp:P.warp,k:{},letter:(p,w2,q)=>fn(curve(p,false),w2,q)};letters(s,x,y,z,w,o)};
const fitZ=(s,w,ls=.2)=>w/textW(s,1,ls);
function drawMore(name,seed=1){SEED=seed;uid=0;M=[1,0,0,1,0,0];G=g;P={k:{},letter(){}};g.globalAlpha=1;g.globalCompositeOperation='source-over';g.filter='none';g.setLineDash([]);MORE[name]();return cv.toDataURL('image/jpeg',.93).slice(23)}
