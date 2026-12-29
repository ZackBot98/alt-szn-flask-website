// Hand-drawing core. Everything is a list of points that gets wobbled and inked by a "pen" (see pens.js),
// so the same cast can be drawn in any style, and re-seeding the wobble makes the line boil like real animation.
const W=1080,H=1920,cv=document.getElementById('c');cv.width=W;cv.height=H;
const g=cv.getContext('2d',{willReadFrequently:false});
const canvas=(w=W,h=H)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};
const hsh=(k,s)=>{const q=Math.sin(k*127.1+s*311.7+17.3)*43758.5453;return (q-Math.floor(q))*2-1};
const N=(x,s,per=0)=>{const i=Math.floor(x),f=x-i,u=f*f*(3-2*f),m=k=>per?((k%per)+per)%per:k;return hsh(m(i),s)*(1-u)+hsh(m(i+1),s)*u};
const cl=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)),lerp=(a,b,p)=>a+(b-a)*p;
const hex=s=>[1,3,5].map(i=>parseInt(s.slice(i,i+2),16));
const mix=(a,b,p)=>{const x=hex(a),y=hex(b);return '#'+x.map((v,i)=>Math.round(lerp(v,y[i],cl(p))).toString(16).padStart(2,'0')).join('')};
let SEED=1,uid=0;const sd=()=>SEED*13.7+(++uid)*3.11;
// ---- transforms (points are mapped before inking, so textures never stretch) ----
let M=[1,0,0,1,0,0];
const map=([x,y])=>[M[0]*x+M[2]*y+M[4],M[1]*x+M[3]*y+M[5]],scaleNow=()=>Math.hypot(M[0],M[1]);
function at(x,y,s,r,f,flip=1){const o=M,c=Math.cos(r),n=Math.sin(r),b=[s*flip*c,s*flip*n,-s*n,s*c,x,y];
 M=[o[0]*b[0]+o[2]*b[1],o[1]*b[0]+o[3]*b[1],o[0]*b[2]+o[2]*b[3],o[1]*b[2]+o[3]*b[3],o[0]*x+o[2]*y+o[4],o[1]*x+o[3]*y+o[5]];f();M=o}
// ---- curves: [x,y] is smooth, [x,y,1] is a corner ----
function curve(pts,closed=true){const q=[];pts.forEach(p=>{let m=map(p);if(P.warp)m=P.warp(m);q.push(m);if(p[2])q.push(m)});const n=q.length,out=[],get=i=>closed?q[(i+n)%n]:q[cl(i,0,n-1)];
 for(let i=0;i<(closed?n:n-1);i++){const a=get(i-1),b=get(i),c=get(i+1),d=get(i+2),len=Math.hypot(c[0]-b[0],c[1]-b[1]);if(len<.01)continue;const k=Math.max(2,Math.ceil(len/6));
  for(let j=0;j<k;j++){const t=j/k,t2=t*t,t3=t2*t;out.push([0,1].map(z=>.5*(2*b[z]+(c[z]-a[z])*t+(2*a[z]-5*b[z]+4*c[z]-d[z])*t2+(3*b[z]-a[z]-3*c[z]+d[z])*t3)))}}
 if(!closed)out.push(q[n-1]);return out}
const arcs=p=>{let s=0;return p.map((q,i)=>{if(i)s+=Math.hypot(q[0]-p[i-1][0],q[1]-p[i-1][1]);return s})};
function wob(p,amp,freq,s,closed=true){const a=arcs(p),L=a[a.length-1]||1,per=closed?Math.max(3,Math.round(L/freq)):0,k=closed?per/L:1/freq;return p.map((q,i)=>[q[0]+N(a[i]*k,s,per)*amp,q[1]+N(a[i]*k,s+50,per)*amp])}
// a line whose thickness changes like a real pen: returns a polygon
function ribbon(p,w,s,{taper=.6,vary=.35,freq=110}={}){const a=arcs(p),L=a[a.length-1]||1,l=[],r=[];p.forEach((q,i)=>{const o=p[Math.max(0,i-1)],n=p[Math.min(p.length-1,i+1)],dx=n[0]-o[0],dy=n[1]-o[1],m=Math.hypot(dx,dy)||1,e=Math.min(a[i],L-a[i]),tp=1-taper*Math.pow(1-cl(e/Math.min(L*.35,w*5)),2),h=w/2*tp*(1+vary*N(a[i]/freq,s));l.push([q[0]-dy/m*h,q[1]+dx/m*h]);r.push([q[0]+dy/m*h,q[1]-dx/m*h])});return l.concat(r.reverse())}
const trace=(c,p)=>{c.beginPath();p.forEach((q,i)=>i?c.lineTo(q[0],q[1]):c.moveTo(q[0],q[1]));c.closePath()};
const bbox=p=>{let a=1e9,b=1e9,c=-1e9,d=-1e9;for(const [x,y] of p){a=Math.min(a,x);b=Math.min(b,y);c=Math.max(c,x);d=Math.max(d,y)}return [a,b,c,d]};
// closed outline as one continuous pen line that overshoots its own start a little
const loop=(p,over=18,s=0)=>{const n=p.length,k=Math.floor((hsh(s,3)*.5+.5)*n)%n,o=[];for(let i=0;i<n+Math.min(n-1,Math.round(over/6));i++)o.push(p[(i+k)%n]);return o};
// back-and-forth shading strokes across a shape
function hatch(p,ang,gap,s,jit=.35){const [x0,y0,x1,y1]=bbox(p),cx=(x0+x1)/2,cy=(y0+y1)/2,R=Math.hypot(x1-x0,y1-y0)/2+gap,c=Math.cos(ang),n=Math.sin(ang),out=[];let k=0;for(let v=-R;v<=R;v+=gap*(1+jit*hsh(k,s))){const u=R*(1+.03*hsh(k,s+9)),b=gap*1.2*hsh(k,s+4)*.5;out.push([[-u,v],[-u*.3,v+b*.6],[u*.35,v-b*.5],[u,v+b]].map(([X,Y])=>[cx+X*c-Y*n,cy+X*n+Y*c]));k++}return out}
// ---- shapes built from points ----
const ell=(x,y,rx,ry=rx,n=10,a0=0)=>[...Array(n)].map((_,i)=>{const a=a0+i/n*Math.PI*2;return [x+Math.cos(a)*rx,y+Math.sin(a)*ry]});
const cloud=(x,y,rx,ry,n,d=.16)=>{const o=[],q=(a,k,c)=>o.push([x+Math.cos(a)*rx*k,y+Math.sin(a)*ry*k,...(c?[1]:[])]);for(let i=0;i<n;i++){const a=i/n*Math.PI*2,b=Math.PI*2/n,j=1+.07*hsh(i,n+3);q(a,1-d,1);q(a+b*.2,1.03*j);q(a+b*.5,(1+d*.55)*j);q(a+b*.8,1.03*j)}return o};
const box=(x,y,w,h)=>[[x,y,1],[x+w,y,1],[x+w,y+h,1],[x,y+h,1]];
function tube(pts,w0,w1=w0){const o=M;M=[1,0,0,1,0,0];const c=curve(pts,false),a=arcs(c),L=a[a.length-1],l=[],r=[];M=o;const st=Math.max(1,Math.floor(c.length/9));for(let i=0;i<c.length;i+=st){const p=c[Math.max(0,i-1)],n=c[Math.min(c.length-1,i+1)],dx=n[0]-p[0],dy=n[1]-p[1],m=Math.hypot(dx,dy)||1,h=lerp(w0,w1,a[i]/L)/2;l.push([c[i][0]-dy/m*h,c[i][1]+dx/m*h]);r.push([c[i][0]+dy/m*h,c[i][1]-dx/m*h])}return l.concat(r.reverse())}
// ---- our own hand-drawn alphabet: strokes on a 1-high grid. S = smooth, otherwise corners ----
const S=1,AB={A:[.8,[[0,1],[.4,0],[.8,1]],[[.15,.66],[.66,.64]]],B:[.66,[[.02,0],[0,1]],[S,[0,.02],[.42,.02],[.56,.22],[.4,.45],[.02,.47]],[S,[.02,.47],[.48,.5],[.66,.74],[.46,.98],[0,.99]]],C:[.7,[S,[.68,.17],[.42,0],[.1,.22],[.02,.58],[.18,.93],[.48,1],[.7,.83]]],D:[.7,[[.02,0],[0,1]],[S,[0,.01],[.44,.08],[.7,.5],[.42,.93],[0,1]]],E:[.6,[[.6,0],[.02,.02],[0,1],[.62,.98]],[[.02,.5],[.5,.47]]],F:[.58,[[.58,0],[.02,.02],[0,1]],[[.02,.5],[.48,.47]]],G:[.74,[S,[.68,.17],[.42,0],[.1,.22],[.02,.58],[.18,.93],[.48,1],[.72,.8]],[[.42,.57],[.73,.56],[.72,.98]]],H:[.66,[[0,0],[.02,1]],[[.66,0],[.64,1]],[[.02,.51],[.65,.48]]],I:[.12,[[.06,0],[.06,1]]],J:[.54,[S,[.52,0],[.53,.55],[.46,.92],[.2,1],[0,.76]]],K:[.66,[[.02,0],[0,1]],[[.6,0],[.03,.56]],[[.2,.42],[.66,1]]],L:[.56,[[.02,0],[0,.99],[.56,.97]]],M:[.88,[[0,1],[.1,0],[.44,.68],[.78,0],[.88,1]]],N:[.68,[[0,1],[.03,0],[.64,1],[.68,0]]],O:[.78,[S,[.38,0],[.08,.22],[.03,.62],[.3,1],[.66,.85],[.77,.42],[.6,.06],[.34,.01]]],P:[.6,[[.02,0],[0,1]],[S,[0,.02],[.46,.03],[.6,.26],[.42,.52],[.02,.55]]],Q:[.8,[S,[.38,0],[.08,.22],[.03,.62],[.3,1],[.66,.85],[.77,.42],[.6,.06],[.34,.01]],[[.46,.7],[.8,1.08]]],R:[.66,[[.02,0],[0,1]],[S,[0,.02],[.46,.03],[.6,.25],[.42,.48],[.02,.52]],[[.22,.5],[.66,1]]],S:[.6,[S,[.58,.15],[.34,0],[.07,.15],[.13,.41],[.47,.56],[.59,.8],[.32,1],[0,.86]]],T:[.7,[[0,.02],[.7,0]],[[.35,.01],[.34,1]]],U:[.68,[S,[0,0],[.02,.6],[.16,.94],[.4,.99],[.62,.8],[.67,0]]],V:[.72,[[0,0],[.36,1],[.72,0]]],W:[1,[[0,0],[.24,1],[.5,.32],[.76,1],[1,0]]],X:[.68,[[0,0],[.68,1]],[[.66,0],[.02,1]]],Y:[.68,[[0,0],[.34,.5],[.68,0]],[[.34,.5],[.33,1]]],Z:[.64,[[.02,.02],[.62,0],[0,.98],[.64,.97]]],
 '0':[.66,[S,[.34,0],[.06,.25],[.04,.7],[.32,1],[.6,.76],[.63,.28],[.32,0]]],'1':[.3,[[0,.2],[.22,0],[.22,1]]],'2':[.6,[S,[.03,.22],[.28,0],[.55,.2],[.42,.52],[0,.98]],[[0,.98],[.6,.96]]],'3':[.58,[S,[.03,.1],[.36,0],[.52,.22],[.2,.47],[.54,.6],[.5,.9],[.2,1],[0,.88]]],'4':[.66,[[.46,1],[.46,0],[0,.68],[.66,.66]]],'5':[.6,[[.55,0],[.08,.02],[.05,.44]],[S,[.05,.44],[.4,.38],[.59,.66],[.4,.97],[0,.92]]],'6':[.6,[S,[.5,.02],[.12,.35],[.06,.8],[.34,1],[.58,.76],[.4,.5],[.08,.66]]],'7':[.58,[[0,.02],[.58,0],[.2,1]]],'8':[.6,[S,[.3,.46],[.06,.24],[.3,0],[.54,.22],[.3,.46],[.03,.74],[.3,1],[.58,.74],[.3,.46]]],'9':[.58,[S,[.52,.36],[.26,.52],[.04,.28],[.28,0],[.54,.2],[.5,.7],[.24,1]]],
 '?':[.56,[S,[.02,.2],[.24,0],[.54,.16],[.46,.44],[.26,.56],[.26,.72]],[S,[.22,.93],[.31,.955]]],'!':[.14,[[.08,0],[.06,.7]],[S,[.02,.93],[.11,.955]]],'.':[.12,[S,[.01,.945],[.1,.965]]],',':[.14,[S,[.1,.92],[.03,1.12]]],"'":[.1,[[.06,0],[.03,.22]]],'-':[.4,[[.03,.54],[.37,.52]]],':':[.1,[S,[.03,.35],[.07,.38]],[S,[.03,.88],[.07,.91]]],'$':[.62,[S,[.58,.2],[.34,.08],[.07,.2],[.13,.43],[.47,.56],[.59,.77],[.32,.93],[0,.82]],[[.32,-.08],[.3,1.08]]]};
const textW=(s,z,ls=.2)=>[...s].reduce((q,c)=>q+(c===' '?.42:(AB[c]?.[0]??.5)+ls)*z,-ls*z);
// letters(string, x, y(top), size, stroke, {al, c, ls, rot jitter})
function letters(s,x,y,z,w,o={}){const ls=o.ls??.2,tw=textW(s,z,ls);if(o.max&&tw>o.max){const k=o.max/tw;z*=k;w*=k}let q=x-(o.al==='center'?textW(s,z,ls)/2:0);[...s].forEach((c,i)=>{if(c===' '){q+=.42*z;return}const G=AB[c];if(!G)throw Error('no letter '+c);const dy=(o.bounce??.04)*z*hsh(i,7),r=(o.tilt??.05)*hsh(i,5);at(q+G[0]*z/2,y+z/2+dy,z,r,()=>{for(const st of G.slice(1)){const sm=st[0]===S,p=(sm?st.slice(1):st).map(([a,b])=>sm?[a-G[0]/2,b-.5]:[a-G[0]/2,b-.5,1]);P.letter(p,w,o)}});q+=(G[0]+ls)*z})}
