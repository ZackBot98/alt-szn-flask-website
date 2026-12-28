const {Iso,r,o,bars,arc,svg,S,K,W,G}=require('./iso.js');
const f=n=>(+n).toFixed(1),O=S[5];
// "alt" in the site's slab serif. parts() returns one path per letter so they can animate alone.
const TR=46,adv=['a','l','t'].map(c=>G[c].w-TR),x0=G.a.b[0],x1=adv[0]+adv[1]+G.t.b[2];
const parts=(w,cx,cy,c)=>{const k=w/(x1-x0),h=1560*k;let x=-x0;return ['a','l','t'].map((ch,i)=>{const p=`<path transform="translate(${f(cx-w/2+x*k)} ${f(cy+h/2)}) scale(${k})" d="${G[ch].d}" fill="${c}"/>`;x+=adv[i];return p})};
const alt=(c=K,w=350)=>parts(w,205,205,c).join('');
const side=b=>b===O?S[4]:O;
const V={
 cube:b=>{const s=[W,side(b),K],sm=x=>new Iso(x,722,112).box(-.5,-.5,-.5,1,1,1,s);return r(0,700,1080,48,K)+sm(66)+sm(1014)+new Iso(540,662,364).box(-.5,-.5,-.5,1,1,1,s,alt(K,362),bars(b))+arc(104,52,K,540,318)+arc(198,52,W,540,318)},
};
const logo=(b=S[0])=>svg(b,V.cube(b));
module.exports={parts,logo};
// node logo.js writes one SVG per website color into ../colors
if(require.main===module)['violet','blue','teal','green','yellow','orange'].forEach((n,i)=>require('fs').writeFileSync(`${__dirname}/../colors/${n}.svg`,logo(S[i])));
