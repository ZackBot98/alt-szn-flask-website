// The Secret Santa steak. Every event follows the post; the jokes are ours. t = seconds in the video, L = seconds into the scene.
// The cast plays: Walt = the man who tells it, Boyd = his brother, Nana = their mom, Lorraine = their sister, Milo = the brother-in-law.
const PI=Math.PI;
const hat=(k,id,p,s,key='santa_'+id,o={})=>k.on(id,k.use('santa',key),p,{s,rz:-.08,...o});
const H={walt:[[0,5.35,0],.95],boyd:[[0,2.95,-.05],1.15],nana:[[0,3.95,-.2],.62],lorraine:[[-.1,5.05,-.1],1.05],milo:[[0,3.95,0],1.0],dot:[[0,3.4,-.15],1.0],pip:[[0,1.95,-.1],.72],bea:[[0,3.15,-.15],.95]};
const cap=(k,id)=>hat(k,id,...H[id]);
// blood drops falling from a point, for a steak that has not been cooked
const drip=(k,t,x,y,z,n=2,key='d',floor=.0)=>{for(let i=0;i<n;i++){const u=(t*.9+i/n)%1;k.use('drop',key+i,{x:x+.35*k.rn(i,4),y:Math.max(floor,y-3.2*u*u),z,s:Math.min(1,u*6)*(y-3.2*u*u>floor?.9:0)})}};
export const story={based:'rules',
 roles:{walt:'the gift giver',boyd:'his brother',lorraine:'his sister',milo:'brother-in-law',nana:'his mom'},noTag:['hook'],
 async prep(k){const O=k.O;
  k.canvas('limit',700,460,(g,w,h)=>{g.fillStyle='#fffdf8';g.fillRect(0,0,w,h);O.mid(g,'LIMIT',w/2,56,110,{c:'#2b1b33',w:18});O.mid(g,'$25',w/2,210,190,{c:'#e8323f',w:32})});
  k.canvas('slip',620,360,(g,w,h)=>{g.fillStyle='#fffdf8';g.fillRect(0,0,w,h);O.mid(g,'YOU GOT',w/2,50,76,{c:'#2b1b33',w:13});O.mid(g,'BOYD',w/2,170,140,{c:'#ff8a4a',w:24})});
 },
 scenes:{
  hook:{at(k,t,L){k.set('mint');const z=k.smooth(L/4),u=k.pop(L/.5+.55);k.use('title','title1',{x:0,y:9.0,z:-1.2,rz:.004*Math.sin(t*2)},{text:'AM I THE JERK?',from:9,w:6.6});
    k.place('walt',{x:1.05,z:-.4,ry:-.12,s:.98,mood:'flat',armL:'front',armR:'front',aimL:[-.25,.25,.25],aimR:[.1,.25,.25],lean:.015*Math.sin(t*2)});cap(k,'walt');
    k.on('walt',k.use('steak','steak'),[.1,1.95,2.0],{s:1.05*u,rz:.05*Math.sin(t*3),ry:-.1});drip(k,t,1.05,1.0,1.9,2);k.use('puddle','puddle',{x:1.0,y:-.12,z:1.9,s:.75});
    k.place('boyd',{x:-2.05,z:1.0,ry:.42,s:.8,mood:'shocked',look:.8,looky:.4,armL:'cheek',armR:'cheek',lean:-.04});cap(k,'boyd');
    k.shot({at:[0,4.35,0],h:k.lerp(13.4,12.9,z),pitch:.04,up:.455})}},
  // ---- the rules ----
  rules:{at(k,t,L){const c=k.at('Twenty')-.1;
    if(t<c){k.set('butter');const e=k.at('Eight')-.1,h=(i)=>t>e?.22*Math.max(0,Math.sin(Math.min(1,Math.max(0,(t-e-i*.07)/.28))*PI)):0;k.use('tree','tree',{x:0,y:-.15,z:-4.2,s:1.35});
     k.S.riser.visible=true;[['walt',-1.0,1.8,-3.1,.8],['lorraine',1.05,1.8,-3.1,.8],['milo',-2.9,.9,-1.6,.86],['bea',2.95,.9,-1.6,.9],['boyd',-1.15,-.15,-.3,.84],['nana',1.15,-.15,-.3,.86],['dot',-2.5,-.15,1.3,.78],['pip',2.3,-.15,1.4,.95]].forEach(([id,x,y,z,s],i)=>{k.place(id,{x,y:y,z,s,ry:-x*.06,mood:id==='walt'?'flat':'happy',armL:i%2?'hip':'up',armR:i%3?'down':'up',hop:h(i)*(i<8?1:0)});cap(k,id)});
     [[-.75,2.5,'#f0588f'],[.55,2.7,'#5b8fe8'],[1.0,1.9,'#35b3a0']].forEach(([x,z,c],i)=>k.use('present','pr'+i,{x,y:-.15,z,s:.62,ry:.3*k.rn(i,2)},c));
     k.shot({at:[0,3.45,-.6],h:k.lerp(15.4,14.7,L/3),pitch:.09,up:.47})}
    else{k.set('pink');const q=k.at('Very')-.1,z=k.smooth((t-q)/.3);k.place('nana',{x:-.85,s:1.08,ry:.05,mood:'happy',mood2:'angry',mk:1-z,armL:'hip',armR:'up',aimR:[.3,.1+.05*Math.sin(t*5)*(1-z),.35],look:.35*(1-z)});cap(k,'nana');k.use('board','limit',{x:1.2,y:4.55+.05*Math.sin(t*5)*(1-z),z:1.0,rz:-.06,s:.9*k.pop((t-c)/.3)},{w:2.3,h:1.5,tex:'limit'});k.shot({at:[.1,2.9,0],h:k.lerp(9.2,8.3,z),pitch:.03,up:.45})}}},
  // ---- who he got, and what he noticed ----
  pick:{at(k,t,L){const n=k.at('And')-.1;
    if(t<n){k.set('sky');k.place('walt',{s:1,mood:'flat',armL:'hip',armR:'front',aimR:[.1,.3,.1],look:.1,looky:-.5});cap(k,'walt');k.on('walt',k.use('board','slip',{},{w:1.7,h:1.0,tex:'slip',pole:0}),[-.1,2.55,2.1],{s:k.pop((L-.15)/.3),rz:.05});k.shot({at:[0,3.7,0],h:k.lerp(9.4,8.6,L/1.8),pitch:.03,up:.43})}
    else{k.set('peach');k.use('grill','grill',{x:-.75,y:-.15,z:1.0,s:.95});k.place('boyd',{x:-.75,y:1.15,z:-.75,s:1,mood:'happy',eyes:t%1.6<.8?'smile':'open',armL:'hip',armR:'up',aimR:[.05,.1*Math.sin(t*10),.35],hop:.08*Math.abs(Math.sin(t*6)),lean:.05*Math.sin(t*5)});k.on('boyd',k.use('chef','chef'),[0,3.1,0],{s:1.05,rz:.08});for(let i=0;i<4;i++){const u=(t*.55+i/4)%1;k.use('puff','puff'+i,{x:-.75+.7*k.rn(i,1)+.3*Math.sin(u*5+i),y:2.6+3.2*u,z:1.0,s:.6*Math.sin(u*PI)})}
     const p=k.smooth((t-n-.35)/.5);k.place('walt',{x:k.lerp(5.2,2.35,p),z:-1.9,s:.95,ry:-.45,mood:'sly',look:-.9,looky:-.2,armL:'chest',armR:'down',lean:.12*p});k.shot({at:[.2,3.45,0],h:k.lerp(11.6,11.0,(t-n)/2.6),pitch:.07,up:.44})}}},
  // ---- the purchase ----
  buy:{at(k,t,L){k.set('butter');const b=k.at('T-bone')-.12,z=k.smooth((t-b)/.3),s=k.pop((L-.55)/.45);k.use('stool','stool',{x:0,y:-.15,z:1.0,s:1.15});k.use('steak','steak',{x:0,y:2.35+.08*Math.sin(t*2),z:1.0,s:1.12*s*(1+.06*k.hit(t,b,.3)),ry:.35*Math.sin(t*1.3)*(1-z),rz:.04});
    for(let i=0;i<9;i++){const a=i/9*PI*2+t*.35,r=2.75+.12*Math.sin(t*5+i);k.use('heart','sp'+i,{x:Math.cos(a)*r*.82,y:2.6+Math.sin(a)*r,z:-2.9,s:.2*s*(.8+.2*Math.sin(t*6+i*2)),rz:a})}
    k.place('walt',{x:0,y:.4,z:-1.6,s:1,mood:'happy',open:0,armL:'cheek',armR:'cheek',lean:.04*Math.sin(t*2),looky:-.7});k.shot({at:[0,k.lerp(3.5,3.0,z),0],h:k.lerp(k.lerp(10.8,10.0,L/3),7.7,z),pitch:.05,up:.43})}},
  // ---- the unwrapping ----
  open:{at(k,t,L){const s1=k.seg(1).t0-.14;
    if(t<s1){k.set('mint');const m=k.at('meat')-.1,u=k.smooth((L-.02)/.4);k.use('gift','gift',{x:0,y:-.15,z:1.5,s:1});k.use('lid','lid',{x:1.9,y:.1+.6*(1-u),z:2.0,rz:-.9*u,ry:.4,s:.9});k.place('boyd',{y:1.1,z:-.5,s:1.05,mood:'worried',mood2:'shocked',mk:1-k.smooth((t-m)/.15),armL:'front',armR:'front',aimL:[.05,.45*u,.1],aimR:[-.05,.45*u,.1],looky:-.8,look:0});cap(k,'boyd');k.use('steak','steak',{x:0,y:k.lerp(.8,1.72,u),z:1.75,s:.74,rx:-.2,rz:.05*Math.sin(t*12)*(1-k.smooth((t-m)/.4))});k.shot({at:[0,3.2,0],h:k.lerp(9.0,8.4,L/1.3),pitch:.09,up:.44})}
    else{k.set('mint');k.place('walt',{s:1.02,mood:'flat',mood2:'smug',mk:1-k.smooth((t-s1-.7)/.5),armL:'chest',armR:'hip'});cap(k,'walt');k.shot({at:[0,4.35,0],h:k.lerp(7.6,6.4,(t-s1)/2),pitch:.02,up:.45})}}},
  // ---- the reviews ----
  react:{at(k,t,L){k.set('pink');const s1=k.seg(1).t0-.12,e=k.at('Everyone')-.1;
    if(t<e){k.use('stool','stool',{y:-.15,s:1.1});k.place('boyd',{y:.78,s:1.05,mood:'sad',armL:'front',armR:'front',looky:-.8,tip:.05,wob:.6});cap(k,'boyd');k.on('boyd',k.use('steak','steak'),[0,.35,1.95],{s:.72,rx:-.25});drip(k,t,0,.7,2.0,2);k.shot({at:[0,2.5,0],h:k.lerp(8.2,7.5,L/1.4),pitch:.05,up:.43})}
    else if(t<s1){const j=i=>.12*Math.abs(Math.sin(t*9+i));k.place('nana',{x:-1.55,z:1.0,s:.92,ry:.15,mood:'shocked',armL:'cheek',armR:'cheek'});k.place('dot',{x:1.5,z:1.0,s:.85,ry:-.15,mood:'angry',armL:'hip',armR:'cheek'});k.place('lorraine',{x:0,z:-1.4,s:.92,mood:'shocked',open:.8*Math.min(1,(t-e)*3),armL:'cheek',armR:'cheek',lean:.05*Math.sin(t*4)});k.shot({at:[0,3.5,0],h:k.lerp(10.2,9.6,(t-e)/1.8),pitch:.04,up:.44})}
    else{const q=t-s1;k.use('puddle','puddle',{x:-.9,y:-.12,z:2.1,s:.6+.35*k.smooth(q/1.4)});k.use('steak','steak',{x:-.95,y:2.4,z:1.9,s:.95,rz:.1*Math.sin(t*4),ry:.2});drip(k,t*1.3,-.95,1.35,2.0,3);k.place('lorraine',{x:.85,z:-.2,s:1,ry:-.25,mood:'shocked',armL:'point',aimL:[-.2,-.55,.25],armR:'cheek',look:-.8,looky:-.6});k.shot({at:[0,3.15,0],h:k.lerp(9.6,9.0,q/1.6),pitch:.06,up:.43})}}},
  // ---- one vote in favor ----
  inlaw:{at(k,t,L){const s1=k.seg(1).t0-.12;
    if(t<s1){k.set('sky');const b=k.at('brother-in-law')-.15,z=k.smooth((t-b)/.35);k.place('lorraine',{x:-2.55,z:-1.5,s:.86,ry:.15,mood:'angry',armL:'hip',armR:'hip'});k.place('dot',{x:-1.75,z:1.2,s:.8,ry:.15,mood:'angry',armL:'hip',armR:'chest'});k.place('nana',{x:1.85,z:1.0,s:.86,ry:-.15,mood:'angry',armL:'hip',armR:'hip'});k.place('boyd',{x:2.45,z:-1.4,y:.9,s:.86,ry:-.15,mood:'sad',armL:'down',armR:'down'});k.place('milo',{x:0,y:.5,z:-.4,s:1.0,mood:'calm',mood2:'happy',mk:1-z,armL:z>.5?'up':'down',armR:'down',hop:.15*Math.abs(Math.sin((t-b)*8))*z});k.shot({at:[0,k.lerp(3.2,3.0,z),0],h:k.lerp(12.2,8.4,z),pitch:.05,up:.44})}
    else{k.set('butter');k.place('milo',{x:-.55,s:1.12,ry:.2,mood:'happy',armL:'chest',armR:'front',aimR:[.35,.35,0],look:.7,looky:.1,lean:-.05});k.use('steak','steak',{x:1.55,y:2.6+.08*Math.sin(t*3),z:.9,s:.82,ry:-.3});for(let i=0;i<3;i++){const u=((t-s1)*.7+i/3)%1;k.use('heart','lv'+i,{x:.2+1.0*k.rn(i,3),y:4.6+1.6*u,z:.8,s:.42*Math.sin(u*PI),rz:.3*k.rn(i,1)})}k.shot({at:[.15,2.9,0],h:k.lerp(8.4,7.9,(t-s1)/1.8),pitch:.04,up:.45})}}},
  // ---- mom weighs in ----
  mom:{at(k,t,L){const s1=k.seg(1).t0-.12;k.set('mint');
    if(t<s1){const y=k.at('You')-.1,z=k.smooth((t-y)/.3);k.place('walt',{x:1.55,z:-.9,s:.96,ry:-.35,mood:'flat',armL:'down',armR:'down',look:-.7,looky:-.9,tip:.03});k.place('nana',{x:-1.35,z:.9,s:1.02,ry:.45,mood:'worried',mood2:'angry',mk:1-z,armL:'hip',armR:'point',aimR:[-.05,.35+.12*Math.sin(t*11),0],look:.8,looky:1,hop:.06*z*Math.abs(Math.sin(t*9))});k.shot({at:[0,3.45,0],h:k.lerp(10.6,k.lerp(10.0,9.2,z),L/2),pitch:.04,up:.44})}
    else{k.place('walt',{s:1.05,mood:'flat',armL:'down',armR:'down',look:-.35*k.smooth((t-s1-.9)/.3)});k.shot({at:[0,4.2,0],h:k.lerp(7.4,5.9,k.smooth((t-s1)/1.7)),pitch:.02,up:.45})}}},
  // ---- the other gifts ----
  mug:{at(k,t,L){const a=k.at('Mom')-.12,b=k.at('mug',2)-.22,c=k.at('But')-.1;
    if(t<a){k.set('sky');k.place('walt',{s:.98,mood:'flat',armL:'front',armR:'front',aimL:[-.1,.15,0],aimR:[.1,.15,0],looky:-.6});k.on('walt',k.use('watchbook','watchbook'),[0,1.75,1.95],{s:.82,rx:-.12});k.shot({at:[0,3.5,0],h:k.lerp(9.2,8.6,L/2),pitch:.04,up:.44})}
    else if(t<b){k.set('pink');k.place('nana',{s:1.1,mood:'happy',eyes:'smile',armL:'front',armR:'front',lean:.05*Math.sin(t*4)});k.on('nana',k.use('mug','mug'),[0,.62,1.75],{s:.85});k.shot({at:[0,2.5,0],h:k.lerp(7.6,7.1,(t-a)/1),pitch:.04,up:.45})}
    else if(t<c){k.set('pink');const h=k.hit(t,b+.1,.3);k.use('stool','stool',{y:-.15,z:0,s:1});k.use('mug','mug',{x:-.05,y:.75,z:0,s:1.25*(1+.08*h),ry:-.15});k.shot({at:[0,1.55,0],h:k.lerp(5.0,4.4,k.smooth((t-b)/.4)),pitch:.08,up:.43,roll:.02*h*Math.sin(t*70)})}
    else{k.set('sky');k.place('walt',{s:1.05,mood:'flat',armL:'down',armR:'point',aimR:[-.5,-.25,.1],looky:.1});k.shot({at:[0,4.1,0],h:k.lerp(7.8,6.6,(t-c)/2),pitch:.02,up:.45})}}},
  // ---- where it is now ----
  freeze:{at(k,t,L){const s1=k.seg(1).t0-.14;
    if(t<s1){k.set('peach');k.place('boyd',{x:.35,s:1.1,ry:.1,mood:'angry',armL:'hip',armR:'point',aimR:[.2,.15,-.2],look:-.6,looky:.1,hop:.08*Math.abs(Math.sin(t*7))});k.shot({at:[.2,2.3,0],h:k.lerp(7.0,6.5,L/1.5),pitch:.03,up:.44})}
    else{k.set('sky');const q=t-s1;k.S.stand.visible=false;k.use('freezer','freezer',{y:0});k.use('steak','steak',{x:.25,y:3.35+0,z:.6,s:.72,rz:.12,rx:-.05});for(let i=0;i<6;i++)k.use('puff','fr'+i,{x:-1.4+i*.55,y:2.45+.05*Math.sin(t+i),z:1.1+.2*k.rn(i,2),s:.3+.1*k.rn(i,3)});for(let i=0;i<4;i++){const u=(t*.3+i/4)%1;k.use('puff','cold'+i,{x:-1.5+i,y:2.0-1.8*u,z:2.0+u,s:.5*Math.sin(u*PI)})}k.shot({at:[0,3.3,0],h:k.lerp(11.6,8.4,k.smooth(q/2.6)),pitch:.05,up:.44})}}},
  // ---- every gathering since ----
  now:{at(k,t,L){const st=k.at('steak')+.32,s1=k.seg(1).t0-.1,u=k.smooth((t-st)/.18);k.set(t<s1?'peach':'mint');
    if(t<s1){const talk=i=>t<st?.35*Math.max(0,Math.sin(t*(7+i)+i*2)):0;k.use('table','table',{z:1.1,y:-.35,s:[1.02,1,.9]});k.use('pie','pie1',{x:-1.6,y:1.43,z:1.6,s:.62});k.use('plates','pl',{x:1.7,y:1.43,z:1.5,s:.6});k.use('turkey','tk',{x:.1,y:1.43,z:1.4,s:.5});
     k.place('walt',{x:0,y:-.1,z:-1.5,s:.92,mood:'flat',armL:'front',armR:'front',look:0});
     [['boyd',-2.0,.55,-.3,.72,1],['nana',2.0,.45,-.3,.8,-1],['lorraine',-2.65,.3,-2.5,.78,1],['milo',2.7,.3,-2.4,.86,-1]].forEach(([id,x,y,z,s,d],i)=>k.place(id,{x,y,z,s,ry:k.lerp(-d*.35,d*.75,u),look:k.lerp(-d*.5,d*1,u),mood:'happy',mood2:id==='boyd'?'angry':'flat',mk:1-u,open:talk(i),armL:'front',armR:'front'}));
     k.shot({at:[0,3.3,0],h:k.lerp(k.lerp(12.6,11.6,k.smooth(L/5)),9.8,k.smooth((t-st-.25)/.8)),pitch:.07,up:.44})}
    else{const q=t-s1;k.place('walt',{s:1.05,mood:'flat',armL:'down',armR:'down',look:q<.9?-.9:.9,wob:.35});k.place('boyd',{x:-2.35,y:1.6,z:1.6,s:.9,ry:1.0,mood:'angry',look:1});k.place('nana',{x:2.35,y:1.4,z:1.6,s:.9,ry:-1.0,mood:'flat',look:-1});k.on('walt',k.use('sweat','sweat'),[.85,4.9-.5*q,.8],{s:1.1});k.shot({at:[0,4.1,0],h:k.lerp(7.8,6.9,q/1.8),pitch:.02,up:.45})}}},
  // ---- the verdict is yours ----
  verdict:{at(k,t,L){k.set('mint');const v=k.at('Vote')-.1,u=k.pop(L/.4);k.use('title','title2',{x:0,y:9.7,z:-1.2,s:u},{text:"WHO'S THE JERK?",from:9,w:7.2});
    k.S.riser.visible=true;k.place('walt',{x:0,y:1.8,z:-3.1,s:.88,mood:'flat',armL:t>v?'wide':'hip',armR:t>v?'point':'hip',aimR:t>v?[-.3,-.5+.1*Math.sin(t*9),.2]:null});cap(k,'walt');k.place('lorraine',{x:-2.6,y:1.5,z:-3.3,s:.78,ry:.2,mood:'angry',armL:'hip',armR:'hip',look:.6});k.place('milo',{x:2.65,y:1.8,z:-3.0,s:.88,ry:-.2,mood:'happy',armL:'chest',armR:'up',look:-.6,looky:-.4});
    k.use('stool','stool',{x:0,y:-.15,z:.9,s:1});k.use('steak','steak',{x:0,y:1.85+.05*Math.sin(t*3),z:.9,s:.92,ry:.2*Math.sin(t*1.6)});k.use('puddle','puddle',{x:0,y:.7,z:1.0,s:.7});
    k.place('boyd',{x:-2.3,z:.9,s:.86,ry:.25,mood:'angry',armL:'hip',armR:'hip',look:.7});k.place('nana',{x:2.3,z:.9,s:.92,ry:-.25,mood:'worried',armL:'cheek',armR:'hip',look:-.6});k.shot({at:[0,4.5,-.4],h:k.lerp(15.2,14.6,L/4.4),pitch:.07,up:.46})}},
 }};
