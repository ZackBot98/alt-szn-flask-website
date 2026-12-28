// The website look, loaded after kit.js when a video says VIDEO={look:'season',color:'violet',dark:['sceneId']}.
// Flat color, navy ink, slab headlines, everything built from the logo's blocks. No gradients, outlines or rounded cards.
const SZ={violet:'#a9a3ea',blue:'#7cb4f4',teal:'#55cbc9',green:'#86d072',yellow:'#f6c52e',orange:'#ff7d47'},INK='#211b45',WHITE='#ffffff',SLATE='#5b5677';
const isDark=id=>(VIDEO.dark??[]).includes(id),bgOf=id=>isDark(id)?INK:SZ[VIDEO.color??'violet'],hot=()=>VIDEO.color==='orange'||VIDEO.color==='yellow'?SZ.violet:SZ.orange;
let DARK=false;
const setMode=id=>{DARK=isDark(id);VIDEO.bg=bgOf(id);C.ink=DARK?WHITE:INK;C.sub=DARK?'#c9c4ee':'#3d3668';C.btc=SZ.orange;C.alt=SZ.blue;C.good=SZ.green;C.crit=SZ.orange;C.dark=INK};
// Text: 64px and up is Besley (o.f:'sans' or 'slab' overrides), smaller is Libre Franklin. st/sc are ignored: flat color needs no outline.
function T(s,x,y,size,o={}){g.save();g.globalAlpha*=cl(o.a??1);const slab=o.f?o.f==='slab':size>=64,F=z=>`${o.w??(slab?900:700)} ${z}px ${slab?'Besley':'"Libre Franklin"'}`;g.font=F(size);g.letterSpacing=(o.ls??(slab?-size*.022:0))+'px';if(o.max){const m=g.measureText(s).width;if(m>o.max){size*=o.max/m;g.font=F(size);g.letterSpacing=(o.ls??(slab?-size*.022:0))+'px'}}g.textAlign=o.al??'left';g.fillStyle=o.c??C.ink;g.fillText(s,x,y);const m=g.measureText(s).width;g.restore();return m}
function head(l1,l2,a=1,o={}){const s=o.size??108,y=o.y??345,q={a,max:872,f:'slab',...o};T(l1,80,y,s,q);if(l2)T(l2,80,y+s*1.04,s,q)}
function src(s){altCube(116,208,40);T(s,172,219,28,{w:600,c:C.sub,max:780})}
function note(s,a=1,y=1335){T(s,80,y,29,{w:600,c:C.sub,a,max:872})}
function captions(t){let i=0;for(let k=0;k<chunks.length;k++)if(t>=chunks[k][0].t0-.13)i=k;const ch=chunks[i];if(t>ch[ch.length-1].t1+.35)return;g.save();g.font='800 66px "Libre Franklin"';const sp=g.measureText(' ').width,ws=ch.map(w=>g.measureText(w.w).width),tot=ws.reduce((a,b)=>a+b,0)+sp*(ch.length-1),z=Math.min(1,820/tot)*lerp(.92,1,back(pr(t,ch[0].t0-.13,.16)));g.translate(516,1445);g.scale(z,z);g.fillStyle=DARK?WHITE:INK;g.fillRect(-tot/2-32,-76,tot+64,108);let x=-tot/2;ch.forEach((w,k)=>{const now=(t>=w.t0-.1||(!i&&!k))&&(k===ch.length-1||t<ch[k+1].t0-.1),on=t>=w.t0-.1||(!i&&!k);T(w.w,x,0,66,{f:'sans',w:800,c:now?(DARK?'#5a49d6':SZ.yellow):on?(DARK?INK:WHITE):(DARK?'#8d88a8':'#9d97c4')});x+=ws[k]+sp});g.restore()}
// ---- blocks. x runs right and down, y left and down, z up; u = pixels per unit; [top,left,right] colors ----
const iso=(cx,cy,u)=>(x,y,z)=>[cx+(x-y)*.8660254*u,cy+(x+y)*.5*u-z*u];
const quad=(p,c)=>{g.beginPath();p.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.closePath();g.fillStyle=c;g.fill();g.strokeStyle=c;g.lineWidth=1;g.lineJoin='round';g.stroke()};
function block(P,x,y,z,a,b,h,[t,l,r],left,right){quad([P(x,y,z+h),P(x+a,y,z+h),P(x+a,y+b,z+h),P(x,y+b,z+h)],t);quad([P(x,y+b,z+h),P(x+a,y+b,z+h),P(x+a,y+b,z),P(x,y+b,z)],l);quad([P(x+a,y+b,z+h),P(x+a,y,z+h),P(x+a,y,z),P(x+a,y+b,z)],r);
 const u=(P(1,0,0)[0]-P(0,0,0)[0])/.8660254,face=(q,s,f)=>{g.save();g.translate(...q);g.transform(.8660254*u/410,s*.5*u/410,0,u/410,0,0);f();g.restore()};if(left)face(P(x,y+b,z+h),1,left);if(right)face(P(x+a,y+b,z+h),-1,right)}
const STD=()=>[WHITE,hot(),DARK?SZ.violet:INK];
// One cube centred on x,y. left/right draw on a 410x410 face.
const cube=(x,y,u,col,left,right)=>block(iso(x,y,u),-.5,-.5,-.5,1,1,1,col??STD(),left,right);
// Column standing on y (its front bottom corner), h pixels tall.
const column=(x,y,u,h,col)=>block(iso(x,y-u,u),0,0,0,1,1,h/u,col??STD());
const ALT=(()=>{const k=GLYPHS,ad=['a','l','t'].map(c=>k[c].w-46),x0=k.a.b[0],s=362/(ad[0]+ad[1]+k.t.b[2]-x0);let x=-x0;return ['a','l','t'].map((c,i)=>{const o={p:new Path2D(k[c].d),x:24+x*s,s};x+=ad[i];return o})})();
const altFace=()=>{g.fillStyle=INK;for(const l of ALT){g.save();g.translate(l.x,205+780*l.s);g.scale(l.s,l.s);g.fill(l.p);g.restore()}},barFace=c=>()=>{g.fillStyle=c??VIDEO.bg;[85,155,230,310].forEach((h,i)=>g.fillRect(47+i*82,362-h,62,h))};
const altCube=(x,y,u)=>cube(x,y,u,STD(),altFace,barFace());
// Signal waves over a point; p 0..1 switches them on.
function waves(x,y,r,p=1){[[.52,DARK?SZ.violet:INK,0],[1,WHITE,.35]].forEach(([k,c,d])=>{const q=cl((p-d)/.65);if(q<=0)return;g.save();g.globalAlpha*=cl(q*3);g.beginPath();g.arc(x,y,r*k*back(q),-Math.PI*.8,-Math.PI*.2);g.strokeStyle=c;g.lineWidth=r*.27;g.lineCap='butt';g.stroke();g.restore()})}
function tag(s,x,y,size=44,o={}){g.save();g.globalAlpha*=cl(o.a??1);g.font=`800 ${size}px "Libre Franklin"`;const w=g.measureText(s).width,X=o.al==='center'?x-w/2-20:x;g.fillStyle=o.bg??C.ink;g.fillRect(X,y-size*.98,w+40,size*1.4);T(s,X+20,y,size,{f:'sans',w:800,c:o.c??VIDEO.bg});g.restore();return w+40}
function endCard(l1,l2,t,L,o={}){const a=eo(pr(L,.05,.3)),b=eo(pr(L,.7,.35));head(l1,l2,a,{y:o.y??700,size:o.size??128});(o.small??['Not financial advice']).forEach((s,i)=>T(s,80,1010+i*52,34,{w:600,c:C.sub,a:b,max:872}))}
// Scene changes between two backgrounds burst out from the middle, like the logo.
function render(t){g.globalAlpha=1;let k=0;starts.forEach((s,i)=>{if(t>=s[1])k=i});const id=starts[k][0],L=t-starts[k][1],f=SCENES[id];if(!f)throw Error('no scene '+id);setMode(id);const c=VIDEO.bg,prev=k?bgOf(starts[k-1][0]):c,p=L/.42;g.save();if(prev!==c&&p<1){bg(prev);const R=q=>Math.max(0,eo(q)*1250);[[SZ.orange,p*1.25],[SZ.yellow,p*1.25-.08],[c,p*1.25-.17]].forEach(([q,z])=>{if(z>0)circ(W/2,820,R(z),q)});g.beginPath();g.arc(W/2,820,R(p*1.25-.17),0,7);g.clip()}else bg(c);f(t,L);g.restore();captions(t)}
