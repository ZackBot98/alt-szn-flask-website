// The missing face in the family photo. t = seconds in the video, L = seconds into the scene.
const P2=Math.PI/2;
// the family, posed for the picture (Dot is not in it)
function family(k,o={}){const z=o.z??0,y=-.15;
 k.place('walt',{x:-2.75,y,z:z-1.7,ry:.12,s:.95,eyes:'sleep',mood:'flat',lean:.05,...o.walt});
 k.place('lorraine',{x:-.35,y,z:z-1.8,ry:.05,s:.95,mood:'happy',armL:'hip',armR:'up',...o.lorraine});
 k.place('boyd',{x:2.25,y,z:z-.7,ry:-.14,s:1,mood:'happy',open:.5,wide:1,armL:'wide',armR:'up',...o.boyd});
 k.place('crumb',{x:-1.05,y,z:z+.9,ry:.05,s:.92,mood:'calm',armL:'up',armR:'down',...o.crumb})}
// Dot's paper face, stuck over someone else's
const FACE={walt:[4.05,1.5,.55],lorraine:[3.2,1.52,.5],boyd:[1.95,1.68,.45],crumb:[1.62,1.22,.3]};
function mask(k,id,o={}){const [y,s,dz]=FACE[id],q=k.S.toy(id);return k.on(id,k.use('cutout','mask_'+id,{},{w:1.55,h:1.55,tex:'dotface',bend:.1}),[0,y+(o.y??0),q.z(0,y)+dz+(o.z??0)],{s,rz:o.rz??0,rx:o.rx??0})}
export const story={
 roles:{crumb:'also a pigeon',dot:'the host',boyd:'her husband',lorraine:'mother-in-law',walt:'father-in-law'},noTag:['hook'],
 async prep(k,clear){
  // 1. Dot's face, cut out of paper
  k.S.back.visible=k.S.stand.visible=false;k.place('dot',{y:0,mood:'happy',open:.75,wide:1});k.S.toy('dot').root.position.set(0,0,0);k.shot({at:[0,2.2,0],h:4.5,pitch:.02,up:.5});for(const e of ['aL','aR','hL','hR'])k.S.toy('dot')[e].visible=false;k.snap('dotface',640,640,{border:13});for(const e of ['aL','aR','hL','hR'])k.S.toy('dot')[e].visible=true;clear();
  // 2. the family photo   3. the improved family photo
  const cam=()=>k.shot({at:[-.15,2.75,0],h:7.4,pitch:.07,up:.5});k.set('pink');family(k);cam();k.snap('family',1040,840,{clear:1});clear();
  k.set('pink');family(k,{walt:{eyes:'open'}});for(const id of ['walt','lorraine','boyd','crumb'])mask(k,id);cam();k.snap('fixed',1040,840,{clear:1});clear();
  // 4. the post
  const O=k.O,T=k.S.texs;k.canvas('post',920,1680,(g,w,h)=>{g.fillStyle='#fffdf8';g.fillRect(0,0,w,h);g.fillStyle='#f0588f';g.beginPath();g.arc(110,130,62,0,7);g.fill();O.mid(g,'L',110,96,68,{c:'#fffdf8',w:13});O.text(g,'LORRAINE',210,98,62,{c:'#2b1b33',w:11});g.drawImage(T.family.image,0,240,w,w*840/1040);O.mid(g,'THE WHOLE',w/2,1090,104,{c:'#2b1b33',w:19});O.mid(g,'FAMILY!',w/2,1250,132,{c:'#e8323f',w:25});for(let i=0;i<3;i++){g.fillStyle='#e8323f';g.save();g.translate(260+i*200,1530);g.scale(1.5,1.5);g.beginPath();g.moveTo(0,40);g.bezierCurveTo(-70,-8,-48,-52,-20,-46);g.bezierCurveTo(-8,-44,0,-34,0,-26);g.bezierCurveTo(0,-34,8,-44,20,-46);g.bezierCurveTo(48,-52,70,-8,0,40);g.fill();g.restore()}});
 },
 scenes:{
  // ---- the hook: the ridiculous photo and the question ----
  hook:{at(k,t,L){k.set('mint');const u=k.pop(L/.5+.55),z=k.smooth((L-1.2)/3.2);
    k.use('title','title1',{x:0,y:8.62,z:-1.0,rz:.004*Math.sin(t*2)},{text:'AM I THE JERK?',from:9,w:6.5});
    k.use('frame','frame1',{x:.12,y:5.3,z:-1.5,s:.98+.02*u,rz:.012*Math.sin(t*1.7)},{w:5.2,h:4.2,tex:'fixed'});
    k.use('stool','stool',{x:-1.7,y:-.15,z:1.3,s:.95});k.place('dot',{x:-1.7,y:.66,z:1.3,ry:.24,s:.88,mood:'angry',mood2:'happy',mk:1-k.smooth((t-k.at('face')+.1)/.3),armR:'point',aimR:[-.15,.95+.08*Math.sin(t*7),-.75],armL:'hip',look:.35*(1-k.smooth((t-k.at('face'))/.3)),looky:.3*(1-z),lean:.03*Math.sin(t*3.1)});
    k.shot({at:[0,4.35,0],h:k.lerp(13.1,12.7,z),pitch:.04,up:.44})}},
  // ---- court ----
  court:{at(k,t,L){k.set('mint');const h1=k.at('Order',1)+.06,h2=k.at('Order',2)+.06,sw=h=>t<h-.22?0:t<h?k.smooth((t-h+.22)/.22):Math.max(0,1-(t-h)/.25),s=Math.max(sw(h1),sw(h2)),up=k.smooth((L+.2)/.2),b=Math.max(k.hit(t,h1,.3),k.hit(t,h2,.3)),e=k.at('Explain'),v=k.smooth((t-e+.25)/.45);
    k.use('cake','cake',{y:-.15,z:-.55,s:[.9,.9*(1-.05*b),.9]});k.place('crumb',{y:2.16*(1-.05*b)-.02,z:-.55,s:1.1,ry:.12+.3*v,mood:'angry',armL:'high',armL2:'front',ak:1-s,aimL:[-.35,-.1*s,.1],swing:-.5+1.6*s,armR:v>.5?'point':'hip',look:.9*v,looky:-.5*v});
    if(b>.35)k.use('boom','boom',{x:-1.05,y:3.6,z:1.0,s:.5+.5*(1-b)});
    if(t>e-.3)k.place('dot',{x:1.45,z:1.7,ry:-.35,s:.92*Math.max(.05,k.pop((t-e+.35)/.4)),mood:'smug',look:-.8,looky:.9,armL:'hip',armR:'hip'});
    k.shot({at:[.1*v,k.lerp(3.95,3.1,v),0],h:k.lerp(8.6,11.0,v),pitch:.06,yaw:-.05,up:.42,roll:.012*b*Math.sin(t*90)})},
   over(O,g){O.mid(g,'LOOSELY BASED ON A REAL DILEMMA.',515,190,33,{c:'#2b1b33',w:5.6});O.mid(g,'NAMES, DETAILS AND JOKES ARE MADE UP.',515,242,33,{c:'#2b1b33',w:5.6})}},
  // ---- two days of cooking ----
  dinner:{at(k,t,L){k.set('peach');const s1=k.seg(1).t0-.12;
    if(t<s1){const p=(w,n,d=0)=>k.pop((t-k.at(w,n)-d)/.35),ir=k.at('iron'),no=k.at('Nobody'),w=k.smooth((t-no+.1)/.3);
     k.use('table','table',{z:.3});k.use('ham','ham',{x:-1.75,y:1.68,z:.75,s:.98*k.pop((L-.55)/.4)});k.use('pot','pot1',{x:2.55,y:1.68,z:-.25,s:.9*p('cook',1)},'#5fa8a0');k.use('pie','pie1',{x:2.45,y:1.68,z:1.15,s:.85*p('two',1)});k.use('pot','pot2',{x:-2.95,y:1.68,z:-.3,s:.9*p('two',1,.18)},'#6f8fe0');k.use('pie','pie2',{x:-.15,y:1.68,z:1.25,s:.72*p('days',1,.05)});
     k.use('napkins','napkins',{x:1.0,y:1.68,z:1.05,s:.95*k.pop((t-ir)/.3)});
     const q=k.place('dot',{x:-.15,y:1.15,z:-1.15,s:1.12,ry:.05,mood:t<ir?'happy':'calm',mood2:'angry',mk:1-w,armL:t<ir?'wide':'hip',armR:t<ir?'wide':'front',armL2:'wide',armR2:'wide',ak:1-w,aimR:t<ir?null:[.12+.24*Math.sin(t*10)*(1-w),(.52+.05*Math.sin(t*20))*(1-w),.72*(1-w)],look:.15*Math.sin(t*2.2)});
     if(t>ir-.05)k.hold('dot','R',k.use('iron','iron'),{y:-.42,x:.02,z:.08,s:.72});
     k.shot({at:[0,3.15,0],h:k.lerp(10.6,k.lerp(9.8,7.4,w),k.smooth(L/5)),pitch:.13,up:.42})}
    else{const d=k.at('delicious')+.5;k.use('table','table',{z:.6});k.use('napkins','napkins2',{x:-1.35,y:1.68,z:1.1,s:[.9,.35,.9]});k.use('plates','plates',{x:1.7,y:1.68,z:1.0,s:.9});
     const c=.5+.5*Math.sin(t*13);k.place('boyd',{y:.85,z:-.9,s:1.12,mood:'smug',armL:'chest',armR:'front',look:0,mouthK:.8,open:t<k.seg(1).t0?.18*c:0,sx:1+.015*c});k.on('boyd',k.use('napkin','napkin'),[.27,1.13,1.4],{s:.7,rz:-.3+.07*Math.sin(t*12),rx:-.2});k.on('boyd',k.use('crumbs','crumbs'),[-.35,1.12,1.33],{s:.8});
     k.shot({at:[0,3.15,0],h:k.lerp(7.6,6.7,(t-s1)/2.2),pitch:.07,up:.43})}}},
  // ---- the post ----
  post:{at(k,t,L){const s1=k.seg(1).t0-.1;
    if(t<s1){k.set('sky');const p=k.pop((t-k.at('posts')+.25)/.45),q=k.smooth((t-k.at('photo'))/.4);k.use('phone','phone',{x:1.05,y:k.lerp(-4,4.15,p),z:-.9,ry:-.16,rz:.02*Math.sin(t*2),s:1.18},{w:2.75,h:5.02,tex:'post'});
     k.place('dot',{x:-1.35,z:1.0,ry:.42,s:1.05,mood:'calm',mood2:'shocked',mk:1-q,armL:'hip',armR:'down',armR2:'point',ak:1-k.smooth((t-k.at('photo'))/.3),look:.9*p,looky:.7*p});k.shot({at:[.1,3.6,0],h:k.lerp(12.4,11.4,L/3.4),pitch:.06,up:.43})}
    else{k.set('pink');k.place('lorraine',{z:0,s:1.05,ry:.04*Math.sin(t*1.6),mood:'happy',armL:'cheek',armR:'cheek',lean:.05*Math.sin(t*3)});const H=[1,2,3].map(n=>k.at('Heart',n)),X=[[-1.75,5.15],[1.75,4.6],[-1.7,2.1]];H.forEach((h,i)=>{const u=k.pop((t-h+.05)/.28);k.use('heart','heart'+i,{x:X[i][0],y:X[i][1]+.25*(t-h),z:1.1,ry:.25*Math.sin(t*3+i),rz:[.2,-.2,.12][i],s:.86*u})});k.shot({at:[0,3.55,0],h:k.lerp(9.6,8.9,(t-s1)/2.4),pitch:.05,up:.43})}}},
  // ---- who is in it ----
  photo:{at(k,t,L){k.set('pink');const b=k.at('Boyd')-.12,w=k.at('Walt')-.1,p=k.at('pigeon')-.35,c=k.seg(1).t0-.25,turn=k.smooth((t-c)/.55);
    family(k,{boyd:{mood:'happy',open:.55+.1*Math.sin(t*8),hop:t>b&&t<w?.09*Math.abs(Math.sin(t*9)):0},walt:{lean:.07+.05*Math.sin(t*1.5),tip:.05},crumb:{ry:k.lerp(-.75,.02,turn),mood:'flat',mood2:'smug',mk:1-turn,look:k.lerp(-.8,0,turn),armL:'up',armR:t>c?'chest':'down'}});
    if(t<b){k.use('frame0','frame0',{x:-.2,y:3.35,z:1.7});k.shot({at:[-.2,3.35,0],h:k.lerp(17.4,16.2,L/1.4),pitch:.03,up:.42})}
    else if(t<w)k.shot({at:[2.25,2.35,-.7],h:k.lerp(6.6,6.1,(t-b)/1),pitch:.05,yaw:.03,up:.42});
    else if(t<p){for(let i=0;i<3;i++){const u=((t*.55+i/3)%1);const z=k.use('zzz','zzz',{x:0,y:0,z:0}).children[i];z.position.set(-1.65+.5*u+.12*Math.sin(u*9),4.9+1.5*u,.1);z.scale.setScalar(Math.sin(Math.min(1,u*1.15)*Math.PI)*.95+.001)}k.shot({at:[-2.45,3.95,-1.5],h:k.lerp(7.4,6.8,(t-w)/1.4),pitch:.04,up:.44})}
    else k.shot({at:[-1.05,1.5,.9],h:t<c?k.lerp(6.2,5.6,(t-p)/1.2):k.lerp(4.9,4.4,(t-c)/2),pitch:.06,up:.43})}},
  photo2:{at(k,t,L){k.set('mint');const m=k.at('Me')-.05,u=k.pop((t-m)/.22);k.place('dot',{s:1.1,mood:'smug',mood2:'angry',mk:1-k.smooth((t-m)/.12),armL:t<m?'hip':'wide',armR:t<m?'point':'wide',ry:.06,look:0,hop:.35*Math.max(0,Math.sin(Math.min(1,(t-m)/.3)*Math.PI))*(t>m?1:0),eyeK:1+.25*u});k.shot({at:[0,2.25,0],h:k.lerp(k.lerp(7.6,7.0,L/1.4),4.7,u),pitch:.04,up:.42,roll:-.05*u})}},
  // ---- the fix ----
  craft:{at(k,t,L){k.set('butter');const f=k.at('printed')-.1,gl=k.at('glue')-.15,c=k.at('calendar')-.4,ny=k.seg(1).t0-.12,cu=k.pop((t-c)/.45);k.use('table','table',{z:.3,y:-.15});
    // forty-eight Dots, six across and eight up
    if(t>f)for(let i=0;i<48;i++){const col=i%6,row=Math.floor(i/6),d=((i*29)%48)/48*1.5,u=k.pop((t-f-d)/.25);if(u<=0)continue;k.use('cutout','f'+i,{x:(col-2.5)*1.36,y:.6+row*1.34,z:-3.2,rz:.14*k.rn(i,3)+.03*Math.sin(t*3+i),s:1.02*u},{w:1.5,h:1.5,tex:'dotface',bend:.04})}
    const n=t>ny,sl=k.smooth((t-c+.1)/.4);k.place('dot',{x:-1.25*sl,ry:.12*sl,y:.95,z:-1.0,s:1.12,mood:t<gl?'sly':'happy',armL:t<f?'front':t<c?'up':'front',armR:t<f?'up':t<c?'up':'wide',aimL:null,aimR:null,lean:n?.07*Math.sin(t*9):0,hop:n?.18*Math.abs(Math.sin(t*8)):0,look:t<f?.4:0,eyes:n&&t>ny+.9?'smile':'open'});
    if(t<c){k.hold('dot','R',k.use('scissors','scissors'),{y:.1,z:.18,s:.75,rz:-.2,ry:.1});if(t>gl)k.hold('dot','L',k.use('glue','glue'),{y:-.1,z:.2,s:.95*k.pop((t-gl)/.3),rz:.15})}
    else k.use('calendar','cal',{x:1.42,y:k.lerp(-2,3.5,cu)+(n?.12*Math.abs(Math.sin(t*8)):0),z:.1,ry:-.1,rz:n?.05*Math.sin(t*9):.03,s:.8},{w:3.3,h:3.75,tex:'fixed',ar:.8});
    if(n){k.on('dot',k.use('hat','hat'),[.15,3.55,-.05],{s:.95*k.pop((t-ny)/.3),rz:-.14});const G=k.use('confetti','confetti');G.userData.bits.forEach((b,i)=>{const q=t-ny-.05*Math.abs(k.rn(i,8)),x=k.rn(i,1)*3.4,v=5.2+2.4*Math.abs(k.rn(i,2));b.visible=q>0;b.position.set(x*Math.min(1,.35+q*1.4),4.2+v*q-3.3*q*q,1.4+k.rn(i,4)*1.3);b.rotation.set(q*7+i,q*5+i*2,q*6)})}
    k.shot({at:[0,3.3,0],h:t<c?k.lerp(11.4,10.6,L/5):k.lerp(10.6,10.2,k.smooth((t-c)/.6)),pitch:.07,up:.42})}},
  // ---- the complaints ----
  hall:{at(k,t,L){const s1=k.seg(1).t0-.18;
    if(t<s1){k.set('sky');const b=k.at('book')-.25,z=k.smooth((t-b)/.3);k.use('calendar','cal2',{x:1.75,y:4.3,z:-2.6,rz:.03,s:1.0},{w:3.3,h:3.75,tex:'fixed',ar:.8});k.place('lorraine',{x:-.95,z:.2,s:1.03,ry:.16,mood:'shocked',mood2:'angry',mk:1-z,armL:'hip',armR:'point',armR2:'wide',ak:1-z,aimR:t<b?[.2,.75,-.5]:null,look:t<b?.7:0,eyeK:.92});k.shot({at:[k.lerp(.3,-.6,z),3.65,0],h:k.lerp(11.2,8.6,z),pitch:.05,up:.43})}
    else{k.set('butter');const n=t-k.seg(1).t0;k.place('walt',{s:1,ry:.08*Math.sin(t*1.1),mood:'flat',mute:false,armL:'hip',armR:'chest',lean:.02*Math.sin(t*1.4),tip:n>2?.05*Math.sin((n-2)*6):0});mask(k,'walt',{rz:.03*Math.sin(t*1.7)});k.shot({at:[0,4.1,0],h:k.lerp(8.4,7.4,(t-s1)/2.9),pitch:.03,up:.43})}}},
  // ---- the confrontation ----
  fight:{at(k,t,L){const s1=k.seg(1).t0-.12;
    if(t<s1){k.set('mint');const o=k.at('own')-.1,u=k.smooth((t-o)/.2);k.place('dot',{x:-1.2,z:.9,ry:.46,s:1.04,mood:'angry',armL:'hip',armR:'point',look:.7,looky:.8,hop:u*.22*Math.abs(Math.sin((t-o)*8))});k.place('lorraine',{x:1.35,z:-.9,ry:-.42,s:1,mood:'smug',armL:'hip',armR:'chest',look:-.8,looky:-.5});k.shot({at:[0,3.15,0],h:k.lerp(11,k.lerp(10.6,10.1,u),L/2),pitch:.05,up:.43})}
    else{k.set('mint');const w=k.at('Who')-.15,z=k.smooth((t-s1)/3.6);k.place('lorraine',{s:1.04,ry:-.1+.1*z,mood:'smug',mood2:'sly',mk:1-k.smooth((t-w)/.4),armL:'hip',armR:'chest',look:k.lerp(-.5,0,z),lean:-.03,tip:.05*z});k.shot({at:[0,3.5,0],h:k.lerp(8.6,5.7,z),pitch:.03,up:.43})}}},
  // ---- earlier that evening ----
  flash:{at(k,t,L){k.set('butter');const sn=k.seg(0).t1+.1,sq=k.smooth((t-k.at('squeeze')+.1)/.7),h=k.at('ham');const g=1-.3*sq;
    k.place('lorraine',{x:.95*g+.15,z:-3.0,s:.86,ry:-.1,mood:'happy',armL:'cheek',armR:'up',open:t>h?.6:0});k.place('walt',{x:2.7*g+.05,z:-3.1,s:.84,ry:-.25,mood:'flat',eyes:'sleep',lean:-.08*sq});k.place('boyd',{x:2.4*g+.1,z:-1.2,s:.86,ry:-.3,mood:'happy',open:t>h?.8:.3,wide:1,armL:'wide',armR:'up'});k.place('crumb',{x:.75,y:-.15,z:-.35,s:.74,ry:-.15,mood:'calm',open:t>h?.8:0,noGavel:true,armL:'up',armR:'up'});
    k.place('dot',{x:-1.55,z:2.2,ry:.72,s:1.06,mood:'happy',armL:'front',armR:'front',aimL:[.1,.35,.1],aimR:[-.1,.35,.1],look:.6,eyes:t>sn?'smile':'open',hop:.06*Math.abs(Math.sin(t*6))*sq});k.on('dot',k.use('camera','camera'),[.02,.72,1.75],{s:.8,ry:.0});
    if(t>sn&&t<sn+.35)k.use('boom','boom',{x:-.35,y:2.2,z:3.6,s:.9});
    k.shot({at:[.25,2.75,0],h:k.lerp(12.2,11.2,L/3),pitch:.08,yaw:-.04,up:.43})},
   over(O,g,t,L){const s=O.k.seg(0).t1+.1;O.label(g,'EARLIER',250,250,{z:54,r:-.04,bg:'#f5b52e',p:Math.min(1,L/.2)});if(t>s)O.flash(g,t,s,.55)}},
  // ---- oh ----
  oh:{at(k,t,L){k.set('mint');const n=k.seg(1).t0-.12,u=k.smooth((t-n)/.18),b=k.seg(0).t1;k.place('dot',{s:1.1,mood:'shocked',mood2:'angry',mk:1-u,eyeK:t<n?1.12:1,armL:'down',armR:'down',armL2:'wide',armR2:'wide',ak:1-u,look:t<n&&t>b+.12?(t<b+.45?-1:.95):0,open:0,round:t<n?.8:0,hop:.25*Math.max(0,Math.sin(Math.min(1,Math.max(0,(t-n)/.3))*Math.PI))});if(t<n&&t>b)k.on('dot',k.use('sweat','sweat'),[1.05,2.75-.45*(t-b),1.15],{s:1.1});k.shot({at:[0,2.1,0],h:t<n?k.lerp(5.6,4.4,k.smooth(L/1.3)):k.lerp(7.6,7.0,(t-n)/2),pitch:.03,up:.42})}},
  // ---- the verdict is yours ----
  verdict:{at(k,t,L){k.set('mint');const q=k.seg(1).t0-.15,e=k.seg(1).t1+.12,s=t<e-.2?0:t<e?k.smooth((t-e+.2)/.2):Math.max(0,1-(t-e)/.25),b=k.hit(t,e,.35);k.use('cake','cake',{y:-.15,z:-.55,s:[.9,.9*(1-.05*b),.9]});
    k.place('crumb',{y:2.14,z:-.55,s:1.08,ry:.05,mood:t<q?'calm':'sly',armL:t<q?'up':'high',armL2:'front',ak:t<q?1:t<e-.5?0:t<e-.2?k.smooth((t-e+.5)/.25):1-s,aimL:[-.2,-.1*s,.1],swing:-.5+1.6*s,armR:t<q?'chest':'wide'});if(b>.4)k.use('boom','boom',{x:-1.05,y:3.6,z:1.0,s:.5+.5*(1-b)});
    if(t<q)k.shot({at:[0,3.85,-.4],h:k.lerp(7.6,6.6,L/3.6),pitch:.05,up:.42});
    else{k.S.riser.visible=true;const u=k.pop((t-q)/.4);k.place('lorraine',{x:-2.45,y:2.0,z:-3.3,ry:.2,s:.98,mood:'smug',armL:'hip',armR:'hip',look:.4,looky:-.4});k.place('walt',{x:2.3,y:1.5,z:-3.3,ry:-.16,s:.98,mood:'flat',eyes:'sleep',armL:'down',armR:'hip'});k.place('dot',{x:-2.35,z:1.3,ry:.24,s:.95,mood:'angry',armL:'hip',armR:'point',look:.5});k.place('boyd',{x:2.4,z:1.2,ry:-.24,s:.92,mood:'worried',armL:'front',armR:'down',look:-.5,wob:1});k.on('boyd',k.use('napkin','napkin'),[-.32,1.18,1.42],{s:.62,rz:.3,rx:-.25});
     k.use('title','title2',{x:0,y:9.05,z:-1.2,s:u},{text:"WHO'S THE JERK?",from:9,w:7.6});k.shot({at:[0,3.75,-.4],h:k.lerp(15.3,14.7,(t-q)/4),pitch:.1,up:.47})}}},
 }};
