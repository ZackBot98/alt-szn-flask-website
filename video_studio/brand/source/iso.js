const G=require('./glyphs.json'),S=['#a9a3ea','#7cb4f4','#55cbc9','#86d072','#f6c52e','#ff7d47'],K='#211b45',W='#fff';
const C=.8660254,f=n=>(+n).toFixed(1);
const r=(x,y,w,h,c)=>`<rect x="${f(x)}" y="${f(y)}" width="${f(w)}" height="${f(h)}" fill="${c}"/>`,o=(x,y,R,c)=>`<circle cx="${f(x)}" cy="${f(y)}" r="${f(R)}" fill="${c}"/>`;
const A=(cx,cy,h,c)=>`<path transform="translate(${cx} ${cy+h/2}) scale(${h/1530}) translate(-950 0)" d="${G.A.d}" fill="${c}"/>`;
const poly=(p,c)=>`<path d="M${p.map(q=>q.map(f).join(' ')).join('L')}Z" fill="${c}" stroke="${c}" stroke-width="1.2" stroke-linejoin="round"/>`;
// x runs right and down, y runs left and down, z runs up. u = pixels per unit.
class Iso{constructor(cx,cy,u){Object.assign(this,{cx,cy,u})}
 p(x,y,z){return[this.cx+(x-y)*C*this.u,this.cy+(x+y)*.5*this.u-z*this.u]}
 box(x,y,z,a,b,h,[t,l,R],L='',Q=''){const P=(...v)=>this.p(...v),m=this.u/410;const at=([X,Y],s)=>`matrix(${C*m} ${s*.5*m} 0 ${m} ${f(X)} ${f(Y)})`;
  return poly([P(x,y,z+h),P(x+a,y,z+h),P(x+a,y+b,z+h),P(x,y+b,z+h)],t)+poly([P(x,y+b,z+h),P(x+a,y+b,z+h),P(x+a,y+b,z),P(x,y+b,z)],l)+poly([P(x+a,y+b,z+h),P(x+a,y,z+h),P(x+a,y,z),P(x+a,y+b,z)],R)
  +(L?`<g transform="${at(P(x,y+b,z+h),1)}">${L}</g>`:'')+(Q?`<g transform="${at(P(x+a,y+b,z+h),-1)}">${Q}</g>`:'')}}
// decals are drawn on a 410 x 410 face
const letter=(c=K)=>A(205,207,268,c),bars=c=>[85,155,230,310].map((h,i)=>r(47+i*82,362-h,62,h,c)).join('');
const pt=(a,R,x,y)=>`${f(x+R*Math.cos(a*Math.PI/180))} ${f(y+R*Math.sin(a*Math.PI/180))}`;
const arc=(R,w,c,x,y,s=36)=>`<path d="M${pt(-180+s,R,x,y)}A${R} ${R} 0 0 1 ${pt(-s,R,x,y)}" fill="none" stroke="${c}" stroke-width="${w}"/>`;
const svg=(bg,b)=>`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 1080" width="1080" height="1080"><rect width="1080" height="1080" fill="${bg}"/>${b}</svg>`;
module.exports={Iso,A,r,o,poly,letter,bars,arc,svg,S,K,W,pt,G};
