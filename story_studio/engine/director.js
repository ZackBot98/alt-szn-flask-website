// Reads the script's timing and the story's scenes, and draws any moment of the video.
import {THREE,V,PI,rn,lerp,cl} from './shapes.js';
import {Stage,smooth,pop,hit} from './stage.js';
import {Overlay} from './overlay.js';
const cv=document.getElementById('c'),g=cv.getContext('2d');cv.width=1080;cv.height=1920;
export class Director{
 constructor(T,story,{scale,passes}){Object.assign(this,{T,story,scale});this.S=new Stage({w:Math.round(1080*scale),h:Math.round(1920*scale),passes});this.O=new Overlay(T,story);this.starts=[];T.segs.forEach((s,i)=>{const p=this.starts[this.starts.length-1];if(!p||p.id!==s.scene)this.starts.push({id:s.scene,t0:i?s.t0-.08:0,segs:[s]});else p.segs.push(s)});this.starts.forEach((s,i)=>{s.t1=this.starts[i+1]?.t0??T.dur;s.words=T.words.filter(w=>T.segs[w.seg].scene===s.id&&w.t0>=s.t0-.01&&w.t0<s.t1);if(!story.scenes[s.id])throw Error('no scene '+s.id)});
  const D=this;this.k={S:this.S,T,THREE,V,PI,rn,lerp,cl,smooth,pop,hit,
   ease:(t,a,b,d=.4,from=0)=>lerp(from,b,smooth((t-a)/d)),
   // put a character on stage. Everything not named goes back to its resting state
   place(id,o={}){const q=D.S.toy(id),r=q.root;r.visible=true;Object.assign(q.st,{x:0,y:-.15,z:0,ry:0,s:1,sx:1,sy:1,lean:0,tip:0,hop:0,open:0,wide:.6,round:0,look:0,looky:0,blink:0,mood:'calm',mood2:null,mk:1,armL:'down',armR:'down',armL2:null,armR2:null,ak:1,aimL:null,aimR:null,eyes:'open',browK:1,wob:0,eyeK:1,mouthK:1,noGavel:false,swing:0,mute:false,still:false,talk:1},o);return q},
   use(name,key,o={},arg){const p=D.S.prop(name,key??name,arg);p.position.set(o.x??0,o.y??0,o.z??0);p.rotation.set(o.rx??0,o.ry??0,o.rz??0);const s=o.s??1;Array.isArray(s)?p.scale.set(...s):p.scale.setScalar(Math.max(.0001,s));if(s===0)p.visible=false;return p},
   // hold something in a hand, or wear something on the face; follows the character
   on(id,p,[x,y,z],{s=1,rx=0,ry=0,rz=0}={}){const q=D.S.toy(id);D.follow.push(()=>{q.pose();q.sq.updateWorldMatrix(true,false);const v=V(x,y,z).applyMatrix4(q.sq.matrixWorld);p.position.copy(v);p.quaternion.copy(q.sq.getWorldQuaternion(new THREE.Quaternion())).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(rx,ry,rz)));p.scale.setScalar(s*q.st.s)});return p},
   hold(id,hand,p,o={}){const q=D.S.toy(id);D.follow.push(()=>{q.pose();const h=q['hand'+hand];q.sq.updateWorldMatrix(true,false);const v=V(h[0]+(o.x??0),h[1]+(o.y??0),h[2]+(o.z??0)).applyMatrix4(q.sq.matrixWorld);p.position.copy(v);p.quaternion.copy(q.sq.getWorldQuaternion(new THREE.Quaternion())).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(o.rx??0,o.ry??0,o.rz??0)));p.scale.setScalar((o.s??1)*q.st.s)});return p},
   shot:o=>D.S.shot(o),set:c=>D.S.set(c),
   // absolute time a word starts in this scene: k.at('photo') or k.at('order',2)
   at(w,n=1){const c=x=>x.toLowerCase().replace(/[^a-z0-9]/g,''),q=D.cur.words.filter(x=>c(x.w)===c(w)||(x.w.includes('-')&&x.w.split('-').some(y=>c(y)===c(w))))[n-1];if(!q)throw Error(`no word "${w}" #${n} in ${D.cur.id}`);return q.t0},
   seg:i=>D.cur.segs[i],
   canvas(name,w,h,fn){const c=document.createElement('canvas');c.width=w;c.height=h;fn(c.getContext('2d'),w,h);const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;return D.S.texs[name]=t},
   snap:(n,w,h,o)=>{D.run();return D.S.snap(n,w,h,o)},O:this.O};this.O.k=this.k;this.follow=[]}
 run(){for(const f of this.follow)f()}
 async prep(){await this.prepOnce?.();if(this.story.prep){this.follow=[];this.S.begin();await this.story.prep(this.k,()=>{this.follow=[];this.S.begin()})}}
 sceneAt(t){let s=this.starts[0];for(const q of this.starts)if(t>=q.t0)s=q;return s}
 // talking, blinking and breathing happen by themselves
 live(t){const T=this.T,i=Math.min(T.mouth.length-1,Math.round(t*30)),sp=T.segs.find(s=>t>=s.t0-.03&&t<=s.t1+.08),m=T.mouth[i]||[0,.5,0];for(const q of Object.values(this.S.toys)){if(!q.root.visible)continue;const s=q.st,n=q.id.charCodeAt(0)+q.id.length;s.t=t;if(!s.still){s.sy*=1+.007*Math.sin(t*2.3+n);const u=(t+n*.77)%3.4;s.blink=Math.max(s.blink,u<.15?1-Math.abs(u-.07)/.08:0)}if(sp&&sp.who===q.id&&!s.mute){s.open=Math.max(s.open,cl(m[0]*1.4));s.wide=m[1];s.round=m[2];const a=m[0]*s.talk;s.sy*=1+.028*a;s.sx*=1-.012*a;s.lean+=.018*Math.sin(t*5.1)*s.talk;s.hop+=.05*a}}}
 build(t){const s=this.cur=this.sceneAt(t);this.follow=[];this.S.begin();this.story.scenes[s.id].at(this.k,t,t-s.t0);this.live(t);this.run();return s}
 shot(t,over){const s=this.build(t),c=this.S.draw();if(!over)return c.toDataURL('image/jpeg',.95).slice(23);g.imageSmoothingQuality='high';g.drawImage(c,0,0,1080,1920);this.O.draw(g,t,s.id,t-s.t0);return cv.toDataURL('image/jpeg',.9).slice(23)}
 compose(t,img,tp=t){const s=this.sceneAt(tp);g.imageSmoothingQuality='high';g.drawImage(img,0,0,1080,1920);this.cur=s;this.O.draw(g,t,s.id,t-s.t0);return cv}
}
