// Four pens = four art styles. Each has: paper(), fill(poly,key,o), line(poly-path,w,o), letter(), finish(), plus its own colors and drawing habits.
const layer=canvas(),lg=layer.getContext('2d'),paper=canvas(),pg=paper.getContext('2d'),grain=canvas(),gg=grain.getContext('2d');
function noiseTo(c,fn){const d=c.createImageData(W,H),a=d.data;let s=12345;const r=()=>(s=(s*16807)%2147483647)/2147483647;for(let i=0;i<a.length;i+=4){const v=fn(r,(i/4)%W,Math.floor(i/4/W));a[i]=v[0];a[i+1]=v[1];a[i+2]=v[2];a[i+3]=v[3]}c.putImageData(d,0,0)}
function speckle(c,size,lo,hi,col=[0,0,0]){const t=canvas(Math.ceil(W/size),Math.ceil(H/size)),x=t.getContext('2d'),d=x.createImageData(t.width,t.height),a=d.data;let s=777+size*13;const r=()=>(s=(s*16807)%2147483647)/2147483647;for(let i=0;i<a.length;i+=4){a[i]=col[0];a[i+1]=col[1];a[i+2]=col[2];a[i+3]=lo+(hi-lo)*r()}x.putImageData(d,0,0);c.imageSmoothingEnabled=true;c.drawImage(t,0,0,W,H)}
const clipDo=(c,p,f)=>{c.save();trace(c,p);c.clip();f();c.restore()};
const area=p=>{const [a,b,c,d]=bbox(p);return [Math.floor(a-30),Math.floor(b-30),Math.ceil(c-a+60),Math.ceil(d-b+60)]};
// draw on the layer, rough it up with paper grain, then stamp it down
function grainy(p,f,strength=1){const [x,y,w,h]=area(p);lg.save();lg.globalCompositeOperation='source-over';lg.clearRect(x,y,w,h);f(lg);lg.globalCompositeOperation='destination-out';lg.globalAlpha=strength;lg.beginPath();lg.rect(x,y,w,h);lg.clip();lg.drawImage(grain,0,0);lg.restore();const X=cl(x,0,W),Y=cl(y,0,H),X2=cl(x+w,0,W),Y2=cl(y+h,0,H);if(X2>X&&Y2>Y)g.drawImage(layer,X,Y,X2-X,Y2-Y,X,Y,X2-X,Y2-Y)}
const PENS={};
const smooth=q=>{const o=M,w=P.warp;M=[1,0,0,1,0,0];P.warp=null;const c=curve(q);M=o;P.warp=w;return c};

// ============ 1. FAT MARKER: loud flat color that misses the lines, thick brushy outline ============
PENS.marker={name:'Fat Marker',k:{eye:1.22,pupil:.36,look:.42,line:1,cheek:0},
 col:{ink:'#2a1420',wall:'#ff6f91',wall2:'#ff86a3',floor:'#ffe9c9',cloth:'#dceda0',cloth3:'#cbe085',cloth2:'#f3cfae',dot:'#b56a3f',walt:'#8d5232',lor:'#ffc6a5',boyd:'#f59a7b',hairDot:'#4a1f2b',hairLor:'#ffb21a',hairBoyd:'#e2622a',tash:'#fffaf0',white:'#fffaf0',dress:'#d8246c',dress2:'#ff8dbb',suit:'#7fa03a',suit2:'#5f7d28',tux:'#3b2a3a',cake:'#fff4dd',icing:'#ffb7cc',crumb:'#c9793f',cherry:'#e3262e',lens:'#ffffff',frame:'#ffc52e',pearl:'#fffaf0',wig:'#fffaf0',bird:'#9aa7b8',bird2:'#7c8a9e',neck:'#8a5bb5',neck2:'#4fae7a',beak:'#ffb21a',robe:'#3b2a3a',wood:'#a55a2e',tongue:'#ff7a86',mouth:'#5c1024',teeth:'#ffffff',lips:'#d1122f',lid:'#7cc4c0',b1:'#ffc52e',b2:'#7fc9a8',b3:'#e3262e',b4:'#fffaf0',metal:'#dfe5e8',veil:'#ffe3ec',title:'#fffaf0',cap:'#2a1420',leg:'#ff8f6b',drop:'#bfe9f5'},
 paper(){g.fillStyle=this.col.wall;g.fillRect(0,0,W,H)},
 occ(){},
 fill(p,k,o={}){const c=this.col[k]??k,q=wob(p,4,70,sd()),dx=o.tight?0:7,dy=o.tight?0:6,off=q.map(([x,y])=>[x+dx,y+dy]);
  if(!o.tight){g.fillStyle=this.under??c;trace(g,p);g.fill()}
  g.fillStyle=o.flat?c:mix(c,this.col.ink,.2);trace(g,off);g.fill();if(!o.flat){const [a,b,e,f]=bbox(p),s=Math.min(26,(e-a)*.1);clipDo(g,off,()=>{g.fillStyle=c;trace(g,off.map(([x,y])=>[x-s,y-s*1.1]));g.fill();g.globalAlpha=.07;g.fillStyle='#fff';for(let y=b;y<f;y+=46)g.fillRect(a-20,y+hsh(y,2)*6,e-a+60,20)})}},
 line(p,w,o={}){const c=this.col[o.c??'ink']??o.c;g.fillStyle=c;const q=o.closed?loop(wob(p,2.2,60,sd()),26,uid):wob(p,2.2,60,sd(),false);trace(g,ribbon(q,w*1.75+3,sd(),{taper:o.closed?.35:.55,vary:.5,freq:90}));g.fill()},
 letter(p,w,o){const c=curve(p,false);const a=ribbon(wob(c,3,50,sd(),false),w*1.5+16,sd(),{taper:.1,vary:.2}),b=ribbon(c,w*1.5,sd(),{taper:.1,vary:.25});if(o.back!==0){g.fillStyle=this.col[o.bc??'ink'];g.lineJoin='round';g.lineWidth=14;g.strokeStyle=g.fillStyle;const d=a.map(([x,y])=>[x+7,y+9]);trace(g,d);g.stroke();g.fill();trace(g,a);g.stroke();g.fill()}o._q=(o._q||[]);o._q.push([b,this.col[o.c]??o.c])},
 letterEnd(o){(o._q||[]).forEach(([b,c])=>{g.fillStyle=c;g.strokeStyle=c;g.lineJoin='round';g.lineWidth=5;trace(g,b);g.stroke();g.fill()});o._q=[]},
 finish(){}};

// ============ 2. STORYBOOK: thin scratchy ink, loose watercolor that pools and bleeds ============
PENS.water={name:'Storybook Watercolor',k:{eye:.84,pupil:.3,look:.34,line:.5,cheek:1},
 col:{ink:'#33261f',wall:'#cfdcc0',wall2:'#e7c9a9',floor:'#e6cfae',cloth:'#cfdbe6',cloth2:'#c5cddb',dot:'#c98f63',walt:'#a2704d',lor:'#f3c3a4',boyd:'#eea386',hairDot:'#6d4038',hairLor:'#e3b04b',hairBoyd:'#cf7a43',tash:'#e9e6de',white:'#e9e8e6',dress:'#c14b6d',dress2:'#dd8aa0',suit:'#8a9f63',suit2:'#6d8150',tux:'#5c5a66',cake:'#f3e6cf',icing:'#efb3b6',crumb:'#c08a55',cherry:'#c8403c',lens:'#f4f3ee',frame:'#d59a2b',pearl:'#efe7dc',wig:'#eceae4',bird:'#9db0bd',bird2:'#7f95a5',neck:'#8c79a8',neck2:'#7aa588',beak:'#dc9a3e',robe:'#55505e',wood:'#a8764a',tongue:'#dd7d7b',mouth:'#7a3038',teeth:'#f7f3ea',lips:'#bd2f3b',lid:'#8fb7b4',b1:'#e0b04c',b2:'#8fb29c',b3:'#c8554a',b4:'#a8bcd0',metal:'#cfd6d9',veil:'#e4e8ee',title:'#a8343c',cap:'#33261f',leg:'#d9826a',drop:'#b9d3e4'},
 paper(){const d=pg;d.fillStyle='#fffaf0';d.fillRect(0,0,W,H);speckle(d,2,0,13,[120,95,60]);speckle(d,5,0,9,[150,120,80]);g.drawImage(paper,0,0)},
 occ(p){clipDo(g,p,()=>g.drawImage(paper,0,0))},
 fill(p,k,o={}){const c=this.col[k]??k,[a,b,e,f]=bbox(p),sz=Math.max(e-a,f-b),am=Math.min(9,2+sz*.02);if(!o.open)this.occ(p);g.save();g.globalCompositeOperation='multiply';const off=o.tight?1:Math.min(7,sz*.03);
  for(let i=0;i<4;i++){g.globalAlpha=.25;g.fillStyle=mix(c,'#ffffff',.05*i);trace(g,wob(p,am*(.6+i*.35),30+i*30,sd()).map(([x,y])=>[x+off,y+off]));g.fill()}
  const q=wob(p,am*.6,45,sd()).map(([x,y])=>[x+off,y+off]);clipDo(g,q,()=>{g.globalAlpha=.5;g.strokeStyle=mix(c,'#4a3020',.3);g.lineWidth=Math.min(9,sz*.05);g.filter='blur(2.5px)';trace(g,q);g.stroke();g.filter='none';
   if(sz>60&&sz<900&&!o.flat)for(let i=0;i<3;i++){const x=lerp(a,e,hsh(uid*3+i,5)*.42+.55),y=lerp(b,f,hsh(uid*5+i,6)*.3+.7),r=Math.min(150,sz*(.26+.1*hsh(i,uid))),z=wob(smooth(ell(x,y,r*1.25,r,12)),r*.2,r*.6,sd());g.globalAlpha=.13;g.fillStyle=mix(c,'#5a3f55',.25);trace(g,z);g.fill();g.globalAlpha=.16;g.lineWidth=3;g.strokeStyle=mix(c,'#4a3020',.3);g.stroke()}});g.restore();
  if(sz>60&&!o.flat)clipDo(g,p,()=>{const s=Math.min(16,sz*.055);g.beginPath();g.rect(a-40,b-40,e-a+80,f-b+80);wob(p,s*.5,30,sd()).map(([x,y])=>[x+s,y+s]).forEach((v,i)=>i?g.lineTo(v[0],v[1]):g.moveTo(v[0],v[1]));g.closePath();g.clip('evenodd');g.globalAlpha=.55;g.drawImage(paper,0,0)})},
 line(p,w,o={}){g.fillStyle=this.col[o.c??'ink']??o.c;for(let k=0;k<2;k++){if(k&&w<5)break;const q=o.closed?loop(wob(p,k?3.4:1.8,k?70:45,sd()),k?0:34,uid):wob(p,k?3:1.6,45,sd(),false);g.globalAlpha=k?.42:.92;const n=q.length,cut=k&&n>40?[Math.floor(n*.15),Math.floor(n*(.5+.2*hsh(uid,2)))]:[0,n];trace(g,ribbon(q.slice(...cut),w*(k?.42:.72)+1.2,sd(),{taper:.8,vary:.75,freq:55}));g.fill()}g.globalAlpha=1},
 letter(p,w,o){const c=curve(p,false);g.save();g.globalCompositeOperation='multiply';g.fillStyle=this.col[o.c]??o.c;for(let i=0;i<3;i++){g.globalAlpha=.42;trace(g,ribbon(wob(c,2+i*1.6,40,sd(),false),w*(1.25-i*.16),sd(),{taper:.25,vary:.4,freq:60}));g.fill()}g.restore()},letterEnd(){},
 finish(){}};

// ============ 3. LEGAL PAD: blue ballpoint and highlighters on a yellow pad ============
PENS.pad={name:'Legal Pad Doodle',warp:([x,y])=>[x+N(x/170+y/310,71)*13,y+N(y/160+x/290,72)*13],k:{eye:1.08,pupil:.24,look:.4,line:.6,cheek:0,scribble:1},
 col:{ink:'#1f36a6',hY:'#ffe600',hP:'#ff5fa8',hG:'#7be04a',hO:'#ff9a2e',title:'#1f36a6',cap:'#1f36a6'},
 // tone = how densely it is shaded, h = highlighter color
 tone:{wall:[0],wall2:[0],floor:[0],cloth:[0],cloth2:[.18],dot:[.3],walt:[.44],lor:[0],boyd:[0],hairDot:[1],hairLor:[0,'hP'],hairBoyd:[.45,'hO'],tash:[0],white:[0],dress:[.2,'hO'],dress2:[0,'hO'],suit:[.22,'hG'],suit2:[.45,'hG'],tux:[.95],cake:[0],icing:[0,'hP'],crumb:[.55,'hO'],cherry:[.6,'hP'],lens:[0],frame:[0],pearl:[0],wig:[0],bird:[.34],bird2:[.6],neck:[.5,'hP'],neck2:[.5,'hG'],beak:[0,'hO'],robe:[1],wood:[.55],tongue:[0,'hP'],mouth:[1],teeth:[0],lips:[.55,'hP'],lid:[.5],b1:[0,'hG'],b2:[.3],b3:[0,'hP'],b4:[0,'hO'],metal:[.12],veil:[0],leg:[.15,'hO'],drop:[.12]},
 paper(){const d=pg;d.fillStyle='#fbe98a';d.fillRect(0,0,W,H);speckle(d,2,0,10,[140,110,20]);speckle(d,30,0,12,[170,130,30]);for(let y=236;y<H;y+=74){d.strokeStyle='rgba(86,140,190,.55)';d.lineWidth=3;d.beginPath();d.moveTo(0,y);d.lineTo(W,y+1);d.stroke()}for(const x of [92,102]){d.strokeStyle='rgba(222,80,80,.75)';d.lineWidth=3;d.beginPath();d.moveTo(x,0);d.lineTo(x,H);d.stroke()}
  d.fillStyle='#7a2f22';d.fillRect(0,0,W,86);d.fillStyle='rgba(0,0,0,.16)';d.fillRect(0,86,W,10);d.fillStyle='rgba(255,255,255,.12)';d.fillRect(0,8,W,5);d.strokeStyle='rgba(120,90,10,.5)';d.lineWidth=3;d.setLineDash([12,9]);d.beginPath();d.moveTo(0,122);d.lineTo(W,122);d.stroke();d.setLineDash([]);g.drawImage(paper,0,0)},
 occ(p){clipDo(g,p,()=>g.drawImage(paper,0,0))},
 bic(p,w,a=.85){g.globalAlpha=a;g.fillStyle=this.col.ink;trace(g,ribbon(p,w,sd(),{taper:.4,vary:.45,freq:40}));g.fill();g.globalAlpha=1},
 fill(p,k,o={}){const [t,h]=this.tone[k]??[0],[a,b,e,f]=bbox(p),sz=Math.max(e-a,f-b);if(!o.open)this.occ(p);
  if(h){g.save();g.globalCompositeOperation='multiply';clipDo(g,wob(p,Math.min(9,sz*.05),60,sd()).map(([x,y])=>[x+4,y+3]),()=>{g.fillStyle=this.col[h];g.globalAlpha=.5;g.fillRect(a-20,b-20,e-a+40,f-b+40);const st=34;for(let y=b-10;y<f+10;y+=st-7){g.globalAlpha=.26;trace(g,ribbon([[a-20,y+hsh(y,3)*5],[(a+e)/2,y+hsh(y,4)*6],[e+20,y+hsh(y,5)*5]],st,sd(),{taper:0,vary:.06}));g.fill()}});g.restore()}
  if(t>0)clipDo(g,wob(p,Math.min(6,sz*.03),50,sd()),()=>{const gap=t>=.9?5.2:lerp(17,7,t),w=t>=.9?4.6:2.3;for(const l of hatch(p,-.85+.2*hsh(uid,3),gap,uid))this.bic(l,w,.8);if(t>.4)for(const l of hatch(p,.6+.2*hsh(uid,4),gap*1.15,uid+7))this.bic(l,w*.9,.7);if(t>=.9)for(const l of hatch(p,-.1,gap*1.4,uid+9))this.bic(l,w,.75)});},
 line(p,w,o={}){const n=w>6?3:2;for(let k=0;k<n;k++){const q=o.closed?loop(wob(p,1.4+k*1.3,55,sd()),30,uid+k):wob(p,1.2+k*1.1,50,sd(),false);this.bic(q,2.6+w*.17,.86-k*.12)}},
 letter(p,w,o){const c=curve(p,false);if(o.hl&&!o.solid){}for(let k=0;k<Math.max(4,Math.round(w/3.2));k++){const q=wob(c,w*.36,34,sd(),false).map(([x,y])=>[x+hsh(k,uid)*w*.16,y+hsh(k,uid+3)*w*.16]);this.bic(q,3.6,.85)}},letterEnd(){},
 finish(){}};

// ============ 4. COURTROOM SKETCH: grainy pastels and charcoal on toned paper ============
PENS.court={name:'Courtroom Sketch',k:{eye:.96,pupil:.44,look:.36,line:.72,cheek:1,lids:1},
 col:{ink:'#231a1c',wall:'#7d5a5e',wall2:'#5a3a46',floor:'#6d5143',cloth:'#8fb0a6',cloth2:'#b9a48c',dot:'#b0693e',walt:'#7f4a30',lor:'#f0b592',boyd:'#e58566',hairDot:'#3a2026',hairLor:'#e8b23c',hairBoyd:'#cc5f2a',tash:'#f3ebdd',white:'#f3ebdd',dress:'#b8214f',dress2:'#e2658a',suit:'#66803f',suit2:'#4a5f2c',tux:'#3a3036',cake:'#f3e3c4',icing:'#eba0ad',crumb:'#a9683a',cherry:'#c9252b',lens:'#fbf4e6',frame:'#e6a51f',pearl:'#fbf1e0',wig:'#f6eee0',bird:'#8395a3',bird2:'#5f7180',neck:'#7a4f96',neck2:'#3f8a6a',beak:'#e39a2d',robe:'#2c2429',wood:'#8a4e2a',tongue:'#d9626a',mouth:'#4a1220',teeth:'#fbf4e6',lips:'#b5162c',lid:'#4f9793',b1:'#e6a51f',b2:'#5f9b84',b3:'#c9372f',b4:'#f3e3c4',metal:'#cfd2d0',veil:'#d9d2cc',title:'#fbf1e0',cap:'#fbf1e0',leg:'#d86f55',drop:'#dbe8ea',cloth3:'#5d8078'},
 paper(){const d=pg;d.fillStyle='#b39a80';d.fillRect(0,0,W,H);speckle(d,2,0,46,[70,48,36]);speckle(d,3,0,30,[235,215,190]);speckle(d,14,0,22,[60,40,30]);for(let y=0;y<H;y+=9){d.fillStyle=`rgba(60,40,30,${.03+.03*Math.abs(hsh(y,1))})`;d.fillRect(0,y,W,3)}g.drawImage(paper,0,0);
  gg.clearRect(0,0,W,H);const im=gg.createImageData(W,H),a=im.data;let s=4242;const r=()=>(s=(s*16807)%2147483647)/2147483647;const row=[...Array(H)].map((_,y)=>.5+.5*Math.sin(y/9*Math.PI*2));for(let y=0;y<H;y++)for(let x=0;x<W;x++){const v=r()*.86+.06*row[y]*(.5+.5*Math.sin(x/7));a[(y*W+x)*4+3]=v>.8?235:v>.66?120:v>.5?35:0}gg.putImageData(im,0,0);const t=canvas();t.getContext('2d').drawImage(grain,0,0);gg.clearRect(0,0,W,H);gg.filter='blur(.7px)';gg.drawImage(t,0,0);gg.filter='none'},
 occ(p){clipDo(g,p,()=>g.drawImage(paper,0,0))},
 fill(p,k,o={}){const c=this.col[k]??k,[a,b,e,f]=bbox(p),sz=Math.max(e-a,f-b),q=wob(p,Math.min(5,sz*.03),40,sd());if(!o.open)this.occ(p);const dk=mix(c,'#2a1626',.36),lt=mix(c,'#fff3d6',.42);
  grainy(q,L=>{L.globalAlpha=o.soft??1;L.fillStyle=c;trace(L,q);L.fill();L.globalAlpha=1;clipDo(L,q,()=>{const tw=.55*hsh(uid,31);const st=(col,al,ang,gap,w,s)=>{ang+=tw;L.fillStyle=col;L.globalAlpha=al;for(const l of hatch(q,ang,gap,s)){trace(L,ribbon(l,w,s+l[0][0],{taper:.2,vary:.5,freq:60}));L.fill()}};st(dk,.22,-.9,30,8,uid);st(lt,.34,-.8,28,8,uid+3);
   if(!o.flat){const s=Math.min(48,sz*.17);L.save();L.beginPath();L.rect(a-40,b-40,e-a+80,f-b+80);const z=q.map(([x,y])=>[x-s,y-s*.75]);z.forEach((v,i)=>i?L.lineTo(v[0],v[1]):L.moveTo(v[0],v[1]));L.closePath();L.clip('evenodd');st(dk,.6,-1.05,12,8,uid+5);L.restore();L.save();L.beginPath();L.rect(a-40,b-40,e-a+80,f-b+80);const y=q.map(([X,Y])=>[X+s*.55,Y+s*.6]);y.forEach((v,i)=>i?L.lineTo(v[0],v[1]):L.moveTo(v[0],v[1]));L.closePath();L.clip('evenodd');st(lt,.85,-.7,12,8,uid+6);L.restore()}})})},
 line(p,w,o={}){const c=this.col[o.c??'ink']??o.c,A=arcs(p),Ltot=A[A.length-1],rs=[],n=Math.max(1,Math.round(Ltot/210));
  for(let k=0;k<(w>5?2:1);k++)for(let i=0;i<n;i++){const lo=Math.max(0,(i-.12-.1*hsh(i,uid))/n*Ltot),hi=(i+1.14+.1*hsh(i,uid+2))/n*Ltot;let q=p.filter((_,j)=>A[j]>=lo&&A[j]<=hi);if(o.closed&&hi>Ltot)q=q.concat(p.filter((_,j)=>A[j]<hi-Ltot));if(q.length<2)continue;const m=k?5:2.2,dx=hsh(i,uid+5)*m,dy=hsh(i,uid+6)*m;q=wob(q,1.6+k*1.6,70,sd(),false).map(([x,y])=>[x+dx,y+dy]);rs.push([ribbon(q,w*(k?.5:1.2)+2.2,sd(),{taper:.85,vary:.7,freq:80}),k?.55:.95])}
  if(!rs.length)return;grainy(rs.flatMap(r=>r[0]),L=>{L.fillStyle=c;for(const [r,al] of rs){L.globalAlpha=al;trace(L,r);L.fill()}},.75)},
 letter(p,w,o){const c=curve(p,false);if(o.shadow!==0){const s=ribbon(c.map(([x,y])=>[x+8,y+9]),w*1.15,sd(),{taper:.1,vary:.3});grainy(s,L=>{L.fillStyle=this.col.ink;L.globalAlpha=.85;trace(L,s);L.fill()},.7)}for(let k=0;k<3;k++){const r=ribbon(wob(c,2.5,50,sd(),false),w*(1.1-k*.2),sd(),{taper:.15,vary:.35,freq:60});grainy(r,L=>{L.fillStyle=this.col[o.c]??o.c;L.globalAlpha=.8;trace(L,r);L.fill()},.75)}},letterEnd(){},
 finish(){const h=g.createRadialGradient(540,900,500,540,960,1250);h.addColorStop(0,'rgba(30,14,18,0)');h.addColorStop(1,'rgba(30,14,18,.3)');g.fillStyle=h;g.fillRect(0,0,W,H)}};

let P=PENS.marker;
// what the cast is drawn with
function shape(pts,k,o={}){const p=curve(pts,!o.openPath),z=scaleNow();P.fill(p,k,o);if(o.lw!==0)P.line(p,(o.lw??7)*P.k.line*Math.max(.55,z),{closed:true,c:o.lc})}
const stroke=(pts,w=6,c)=>P.line(curve(pts,false),w*P.k.line*Math.max(.55,scaleNow()),{c});
const limb=(pts,w0,w1,k,o)=>shape(tube(pts,w0,w1),k,o);
const say=(s,x,y,z,w,o={})=>{o._q=[];letters(s,x,y,z,w,o);P.letterEnd(o)};
