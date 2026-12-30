// Left out of the family photo. Every event follows the post; the jokes are ours. t = seconds in the video, L = seconds into the scene.
// The cast plays: Boyd = the husband who tells it, Dot = his wife, Lorraine = his sister, Walt = his brother, Nana = his mom, Pip = his niece.
const PI=Math.PI;
// the relatives, posed for the picture around the turkey. n = which of the pictures it is
function family(k,n=0,o={}){const y=o.y??-.15,q=o.q??1,z=o.z??0,X=o.x??0,P=(id,a)=>k.place(id,{...a,x:X+a.x*q,y:y+(a.y??0)*q,z:z+a.z*q,s:a.s*q,...o[id]});
 const A=[['up','hip'],['cheek','cheek'],['wide','up']][n],m=['happy','happy','shocked'][n];
 P('walt',{x:-2.6,z:-1.9,ry:.12,s:.95,mood:n===2?'shocked':'flat',eyes:n===1?'sleep':'open',lean:[.05,-.06,.03][n],armL:n===2?'up':'hip',armR:'down'});
 P('lorraine',{x:-.2,z:-2.0,ry:.04,s:.95,mood:m,open:[.35,0,.7][n],armL:A[0],armR:A[1],lean:[0,.07,-.06][n]});
 P('nana',{x:2.35,z:-1.2,ry:-.16,s:1.04,mood:'happy',eyes:n===2?'smile':'open',open:[.25,.4,0][n],armL:n===1?'up':'front',armR:n===0?'up':'chest'});
 P('pip',{x:-1.75,z:.75,ry:.14,s:1.02,mood:'happy',open:[.5,.8,.3][n],wide:1,armL:n===1?'up':'wide',armR:n===2?'wide':'up',hop:n===1?.35*q:0});
 k.use('turkey','turkey',{x:X+.75*q,y,z:z+.9*q,s:.86*q,ry:-.1});}
const bubble=(O,g,s,x,y,w,z,c,o={})=>{const h=z+58;g.fillStyle=c;g.beginPath();g.roundRect(x,y,w,h,44);g.fill();O.mid(g,s,x+w/2,y+29,z,{c:o.c??'#2b1b33',w:z*.17})};
const page=(O,g,w,h,who,col)=>{g.fillStyle='#fffdf8';g.fillRect(0,0,w,h);g.fillStyle=col;g.fillRect(0,0,w,210);O.mid(g,who,w/2,72,78,{c:'#2b1b33',w:13})};
export const story={
 roles:{crumb:'also a pigeon',dot:'his wife',boyd:'the host',lorraine:'his sister',walt:'his brother'},noTag:['hook'],
 async prep(k,clear){const O=k.O,X=k.S.texs;
  // 1. the family pictures, three of them
  const cam=(d=0)=>k.shot({at:[-.05+d,2.95,0],h:7.9,pitch:.07,up:.5});
  for(let n=0;n<3;n++){k.set('pink');family(k,n);cam([0,.25,-.2][n]);k.snap('family'+n,1040,840,{clear:1});clear()}
  k.set('pink');family(k,0);k.shot({at:[1.75,3.15,0],h:8.6,pitch:.07,up:.5});k.snap('room',1040,840,{clear:1});clear();
  // 2. the one he asked for
  k.set('butter');k.place('boyd',{x:.75,z:-.3,s:1,ry:-.1,mood:'happy',open:.45,wide:1,armL:'wide',armR:'up'});k.place('pip',{x:-1.35,z:.7,s:1.15,ry:.12,mood:'happy',open:.7,wide:1,armL:'up',armR:'wide'});k.shot({at:[0,2.0,0],h:5.4,pitch:.05,up:.5});k.snap('niece',1040,840,{clear:1});clear();
  // 3. Boyd on his own, with an arm nobody asked for, then "added" to the picture
  k.S.back.visible=k.S.stand.visible=false;k.place('boyd',{y:0,mood:'happy',open:.8,wide:1,armL:'up',armR:'wide'});k.S.toy('boyd').root.position.set(0,0,0);k.on('boyd',k.use('arm3','arm3'),[.1,3.3,.1],{s:1.35,rz:.12});k.shot({at:[0,2.85,0],h:6.7,pitch:.02,up:.5});k.snap('boydcut',760,760);k.S.back.visible=k.S.stand.visible=true;clear();
  k.canvas('edit',1040,840,(g,w,h)=>{g.drawImage(X.room.image,0,0);const b=X.boydcut.image,S=680,x0=425,y0=52,N=190;g.save();g.translate(x0+S/2,y0+S/2);g.rotate(.13);g.translate(-S/2,-S/2);
   for(let i=0;i<N;i++){const u=i/N,m=Math.max(0,(u-.68)/.32),dx=Math.sin(u*34)*26*m;g.globalAlpha=1-.35*m;g.drawImage(b,0,u*760,760,760/N+1,dx,u*S*(1+.12*m),S,S/N*(1+.4*m)+1)}g.globalAlpha=1;
   // one spare eye
   const e=S/760;g.drawImage(b,392,418,76,84,322*e,342*e,76*e,84*e);g.restore()});
  // 4. what is on the phone
  k.canvas('ask1',920,1680,(g,w,h)=>{page(O,g,w,h,'LORRAINE','#ff7fb0');bubble(O,g,'THAT PIC OF',250,300,620,66,'#ffc59a');bubble(O,g,'ME AND PIP?',250,440,620,66,'#ffc59a');bubble(O,g,'. . .',50,640,300,66,'#efe4ec')});
  k.canvas('chat1',920,1680,(g,w,h)=>{page(O,g,w,h,'FAMILY CHAT','#8fb6d8');bubble(O,g,'UM. WE ARE NOT IN',90,280,780,58,'#ffc59a');bubble(O,g,'ANY OF THE PHOTOS',90,412,780,58,'#ffc59a')});
  k.canvas('chat2',920,1680,(g,w,h)=>{g.drawImage(X.chat1.image,0,0);bubble(O,g,'HA HA HA',50,620,480,72,'#ff9fc0');bubble(O,g,'HA HA',50,780,350,72,'#a4dc79');bubble(O,g,'HA HA HA HA HA',50,940,760,72,'#c9b4f0');bubble(O,g,'LOL',50,1100,250,72,'#ff9fc0');bubble(O,g,'HA HA HA',50,1260,480,72,'#a4dc79');bubble(O,g,'HA',50,1420,220,72,'#c9b4f0')});
  k.canvas('chat3',920,1680,(g,w,h)=>{page(O,g,w,h,'FAMILY CHAT','#8fb6d8');bubble(O,g,'WE CAN FIX IT!',50,280,700,72,'#ff9fc0');g.fillStyle='#efe4ec';g.beginPath();g.roundRect(50,450,820,760,50);g.fill();O.mid(g,'AI IS ADDING',460,620,74,{c:'#2b1b33',w:12});O.mid(g,'BOYD...',460,740,104,{c:'#e8323f',w:18});g.fillStyle='#fffdf8';g.beginPath();g.roundRect(130,960,660,80,40);g.fill();g.fillStyle='#f5b52e';g.beginPath();g.roundRect(130,960,500,80,40);g.fill()});
 },
 scenes:{
  // ---- the hook: the photo, and who is outside it ----
  hook:{at(k,t,L){k.set('mint');const u=k.pop(L/.5+.55),z=k.smooth((L-1.2)/3.4),f=k.at('photo')-.15;
    k.use('title','title1',{x:0,y:8.62,z:-1.0,rz:.004*Math.sin(t*2)},{text:'AM I THE JERK?',from:9,w:6.5});
    k.use('frame','frame1',{x:.12,y:5.3,z:-1.5,s:.98+.02*u,rz:.012*Math.sin(t*1.7)},{w:5.2,h:4.2,tex:'family0'});
    k.use('stool','stool',{x:-1.75,y:-.15,z:1.3,s:.9});k.place('boyd',{x:-1.75,y:.62,z:1.3,ry:.2,s:.78,mood:'worried',mood2:'flat',mk:1-k.smooth((t-f)/.3),armR:'point',aimR:[-.05,1.05+.08*Math.sin(t*7),-.75],armL:'hip',look:.6*k.smooth((t-f)/.3),looky:.6*k.smooth((t-f)/.3),lean:.03*Math.sin(t*3.1)});
    k.use('stool','stool2',{x:1.95,y:-.15,z:1.2,s:.8});k.place('dot',{x:1.95,y:.53,z:1.2,ry:-.22,s:.72,mood:'angry',armL:'hip',armR:'hip',look:-.6,looky:.9,lean:.02*Math.sin(t*2.6)});
    k.shot({at:[0,4.35,0],h:k.lerp(13.1,12.7,z),pitch:.04,up:.44})}},
  // ---- court ----
  court:{at(k,t,L){k.set('mint');const h1=k.at('Order',1)+.06,h2=k.at('Order',2)+.06,sw=h=>t<h-.22?0:t<h?k.smooth((t-h+.22)/.22):Math.max(0,1-(t-h)/.25),s=Math.max(sw(h1),sw(h2)),up=k.smooth((L+.2)/.2),b=Math.max(k.hit(t,h1,.3),k.hit(t,h2,.3)),e=k.at('From'),v=k.smooth((t-e+.25)/.45);
    k.use('cake','cake',{y:-.15,z:-.55,s:[.9,.9*(1-.05*b),.9]});k.place('crumb',{y:2.16*(1-.05*b)-.02,z:-.55,s:1.1,ry:.12+.3*v,mood:'angry',armL:'high',armL2:'front',ak:1-s,aimL:[-.35,-.1*s,.1],swing:-.5+1.6*s,armR:v>.5?'point':'hip',look:.9*v,looky:-.5*v});
    if(b>.35)k.use('boom','boom',{x:-1.05,y:3.6,z:1.0,s:.5+.5*(1-b)});
    if(t>e-.3)k.place('boyd',{x:1.45,z:1.7,ry:-.35,s:.82*Math.max(.05,k.pop((t-e+.35)/.4)),mood:'worried',look:-.8,looky:.9,armL:'front',armR:'down'});
    k.shot({at:[.1*v,k.lerp(3.95,3.1,v),0],h:k.lerp(8.6,11.0,v),pitch:.06,yaw:-.05,up:.42,roll:.012*b*Math.sin(t*90)})},
   over(O,g){O.mid(g,'BASED ON A REAL DILEMMA. NAMES,',515,190,33,{c:'#2b1b33',w:5.6});O.mid(g,'DIALOGUE AND JOKES ARE MADE UP.',515,242,33,{c:'#2b1b33',w:5.6})}},
  // ---- hosting ----
  dinner:{at(k,t,L){k.set('peach');const s1=k.seg(1).t0-.14;
    if(t<s1){const p=(w,n=1,d=0)=>k.pop((t-k.at(w,n)-d)/.35),ck=k.at('cooks')-.15,ev=k.at('And',2)-.1,c=k.smooth((t-ck)/.35)*(1-k.smooth((t-ev)/.35)),v=k.smooth((t-ev)/.35);
     k.use('table','table',{z:.3});k.use('turkey','turkey',{x:0,y:1.78,z:.85,s:.6*p('host',1,-.05)});k.use('pot','pot1',{x:-2.5,y:1.78,z:.1,s:.8*p('cooks')},'#5fa8a0');k.use('pie','pie1',{x:-1.75,y:1.78,z:1.2,s:.8*p('two')});k.use('pie','pie2',{x:1.75,y:1.78,z:1.2,s:.8*p('days')});k.use('pot','pot2',{x:2.5,y:1.78,z:.1,s:.8*p('days',1,.18)},'#6f8fe0');k.use('pie','pie3',{x:-1.7,y:2.18,z:1.2,s:.7*p('days',1,.34)});
     const tired=k.smooth((t-k.at('two')+.05)/.3);k.place('dot',{x:-1.42,y:1.5,z:-1.15,s:.92,ry:.1,mood:'happy',mood2:'worried',mk:1-tired,armL:c>.5?'up':'front',armR:c>.5?'front':'front',aimR:c>.5?[0,.25*Math.abs(Math.sin(t*11)),0]:null,look:.5*(1-c),looky:.15,lean:.05*c*Math.sin(t*9)});if(tired>.5&&v<.6)k.on('dot',k.use('sweat','sweat'),[1.0,2.7-.3*((t*1.2)%1),1.0],{s:1.1});
     k.place('boyd',{x:1.4,y:1.4,z:-1.2,s:.86,ry:-.1,mood:'happy',armL:v>.5?'wide':'front',armR:v>.5?'up':'hip',aimR:v>.5?[.12*Math.sin(t*13),0,0]:null,look:-.5*c});
     k.shot({at:[k.lerp(0,-1.0,c),k.lerp(3.35,3.3,c),0],h:k.lerp(k.lerp(11.9,11.3,k.smooth(L/2)),8.4,c),pitch:.11,up:.43})}
    else{const q=t-s1,sh=k.smooth((t-k.at('nothing')+.1)/.2);k.place('walt',{s:1,ry:.05*Math.sin(t*1.1),mood:'flat',armL:'front',armL2:'wide',armR:'front',armR2:'wide',ak:1-sh,lean:.015*Math.sin(t*1.4),tip:.03});k.shot({at:[0,3.85,0],h:k.lerp(9.4,8.0,q/2.8),pitch:.03,up:.43})}}},
  // ---- the neighbor at the door. We are the neighbor ----
  door:{at(k,t,L){const bell=k.at('neighbor')-.1,cut=k.at('So')-.12;
    if(t<cut){k.set('peach');const u=k.smooth((t-bell)/.2),j=.22*Math.max(0,Math.sin(Math.min(1,Math.max(0,(t-bell)/.3))*PI));k.use('table','table',{z:.3});k.use('plates','plates',{x:.1,y:1.78,z:1.0,s:.85});k.use('pie','pie1',{x:-2.3,y:1.78,z:.9,s:.7});k.use('pie','pie2',{x:2.3,y:1.78,z:.9,s:.7});k.place('dot',{x:-1.42,y:1.5+j*.7,z:-1.15,s:.92,ry:.1+.2*u,mood:'calm',mood2:'shocked',mk:1-u,armL:'front',armR:'front',look:.8*u,looky:.9*u,eyeK:1+.05*u});k.place('boyd',{x:1.4,y:1.4+j,z:-1.2,s:.86,ry:-.1+.25*u,mood:'happy',armL:'front',armR:t>bell+.35?'up':'front',look:.8*u,looky:.9*u});k.shot({at:[0,3.35,0],h:k.lerp(11.3,10.9,L/2.4),pitch:.11,up:.43});return}
    k.set('butter');k.S.stand.visible=false;const s1=k.seg(1).t0-.1,r=k.at('So')-.02,u=k.smooth((t-r)/.5),h=t>s1;k.use('doorway','doorway',{z:1.2});
    k.place('boyd',{x:k.lerp(5.2,1.05,u),y:0,z:-.3,s:.86,ry:-.12-.5*(1-u),mood:'happy',open:0,armL:'front',armR:t>k.at('hi')-.15?'up':'hip',aimR:t>k.at('hi')-.15?[.14*Math.sin(t*13),0,0]:null,hop:.16*Math.abs(Math.sin(t*12))*(1-u),look:-.1});
    k.place('dot',{x:k.lerp(6.6,-.95,k.smooth((t-r-.12)/.55)),y:0,z:.35,s:.95,ry:.1,mood:'happy',armL:'front',armR:'front',aimL:[-.12,.1,.05],aimR:[.12,.1,.05],hop:.12*Math.abs(Math.sin(t*12+1))*(1-u)+(h?.14*Math.abs(Math.sin(t*9)):0)});
    const z=k.smooth((t-s1)/.35);if(h){k.on('dot',k.use('pie','pieA'),[0,.62,1.9],{s:.8*k.pop((t-s1)/.25)});k.on('dot',k.use('pie','pieB'),[0,1.02,1.9],{s:.7*k.pop((t-k.at('two')+.1)/.25)})}else k.on('dot',k.use('togo','togo'),[0,.66,1.75],{s:1});
    k.use('mitt','mitt',{x:2.75,y:k.lerp(-1.2,.55,Math.min(1,k.pop((t-cut+.1)/.4)))+(h?.12*Math.sin(t*9):0),z:4.0,ry:.35,s:.8});
    k.shot({at:[k.lerp(0,-.5,z),k.lerp(3.4,2.4,z),0],h:k.lerp(k.lerp(12.2,11.4,(t-cut)/2),7.8,z),pitch:.05,up:.43})}},
  // ---- upstairs, downstairs ----
  split:{at(k,t,L){k.set('mint');k.S.stand.visible=false;const s1=k.seg(1).t0-.25,sn=k.at('turkey')+.42,s3=k.seg(2).t0,u=k.smooth((t-s1)/.6),F=[sn,s3+.18,s3+.95],n=t<F[0]+.12?0:t<F[1]?1:2,q=.66,sq=k.smooth((t-k.at('Squeeze')+.05)/.6);k.use('house','house',{});
    // downstairs: the relatives squeeze in, one flash after another
    const g=.35*(1-sq),bob=t<sn?.05*Math.abs(Math.sin(t*7)):0;family(k,n,{y:0,q,x:-.35,z:.15,walt:{x:-.35-2.6*q-g,open:0},lorraine:{x:-.35-.1*q-g*.2,open:n===0?0:.6,hop:bob},nana:{x:-.35+2.35*q+g,hop:bob*.6},pip:{x:-.35-1.75*q-g*.5}});
    // upstairs: the hosts and the neighbor have no idea
    k.place('boyd',{x:-.1,y:4.95,z:.2,s:.66,ry:.5,mood:'happy',armL:'hip',armR:'up',aimR:[.12*Math.sin(t*11),0,0],look:.5});k.place('dot',{x:1.55,y:4.95,z:.55,s:.68,ry:.62,mood:'happy',open:.3+.3*Math.abs(Math.sin(t*8))*(t<s1||t>sn?1:0),armL:'front',armR:'front',look:.6});k.on('dot',k.use('togo','togo2'),[0,.7,1.7],{s:.95});k.use('mitt','mitt',{x:3.55+.05*Math.sin(t*5),y:5.75+.06*Math.sin(t*8),z:1.2,s:.62});
    const e=k.smooth((t-s3+.1)/.7);k.shot({at:[k.lerp(k.lerp(.7,-.3,u),0,e),k.lerp(k.lerp(6.6,1.95,u),4.15,e),0],h:k.lerp(k.lerp(8.4,k.lerp(9.3,8.8,(t-s1)/3),u),15.3,e),pitch:.05,up:.43})},
   over(O,g,t){const s=O.k.seg(1),h=O.k.at('turkey')+.42,e=O.k.seg(2).t0;for(const x of [h,e+.18,e+.95]){const a=t<x?0:1-(t-x)/.32;if(a>0){g.fillStyle=`rgba(255,255,255,${.72*a})`;g.fillRect(0,0,1080,1920)}}}},
  // ---- one picture, please ----
  ask:{at(k,t,L){const s1=k.seg(1).t0-.12;
    if(t<s1){k.set('sky');const p=k.pop((t-k.at('ask')+.2)/.45);k.use('phone','phoneA',{x:1.05,y:k.lerp(-4,4.15,p),z:-.9,ry:-.16,rz:.02*Math.sin(t*2),s:1.18},{w:2.75,h:5.02,tex:'ask1'});
     k.place('boyd',{x:-1.35,z:1.0,ry:.4,s:.92,mood:'happy',armL:'hip',armR:'front',look:.9*p,looky:.7*p,lean:.02*Math.sin(t*3)});k.shot({at:[.1,3.6,0],h:k.lerp(12.4,11.6,L/3.8),pitch:.06,up:.43})}
    else{k.set('pink');const a=k.at('Found')-.02,f=k.at('family')-.12;k.use('print','p0',{x:-1.6,y:6.55,z:-.9,rz:.1,s:1.0*k.pop((t-a)/.3)},{w:2.5,tex:'niece'});[[1.55,6.75,-1.0,-.09],[1.85,4.55,-1.3,.09],[-1.85,4.35,-1.4,-.1]].forEach(([x,y,z,r],i)=>k.use('print','p'+(i+1),{x,y,z,rz:r+.02*Math.sin(t*4+i),s:k.pop((t-f-i*.2)/.28)},{w:2.7,tex:'family'+i}));
     k.place('lorraine',{x:0,z:.9,s:.74,ry:.04*Math.sin(t*2),mood:'happy',armL:'front',armR:t>f?'wide':'front',lean:.04*Math.sin(t*5)});k.on('lorraine',k.use('phone','phoneB',{},{w:2.75,h:5.02,tex:'ask1'}),[-.66,1.75,1.75],{s:.27,ry:PI+.2,rx:-.1});
     k.shot({at:[0,4.1,0],h:k.lerp(11.4,10.9,(t-s1)/2.4),pitch:.05,up:.44})}}},
  // ---- who is in it ----
  photo:{at(k,t,L){const b=k.at('turkey',1)-.35,c=k.seg(1).t0-.12,d=k.seg(2).t0-.12;
    if(t<b){k.set('pink');family(k,0);k.use('frame0','frame0',{x:-.05,y:3.35,z:1.9});k.shot({at:[-.05,3.35,0],h:k.lerp(17.4,14.6,k.smooth(L/2)),pitch:.03,up:.42})}
    else if(t<c){k.set('pink');family(k,0,{pip:{ry:.5,look:.6}});const h=k.pop((t-b-.1)/.3);k.use('hat','hat',{x:.78,y:1.18,z:1.05,s:.62*h,rz:-.12});k.shot({at:[.75,.85,.9],h:k.lerp(5.0,4.3,(t-b)/1.2),pitch:.12,up:.42})}
    else if(t<d){k.set('mint');const m=k.at('Us')-.05,u=k.pop((t-m)/.22),j=t>m?.35*Math.max(0,Math.sin(Math.min(1,(t-m)/.3)*PI)):0,o={mood:'flat',mood2:'angry',mk:1-k.smooth((t-m)/.12)};k.place('boyd',{x:1.15,s:.95,ry:-.12,...o,armL:t<m?'hip':'wide',armR:t<m?'point':'wide',hop:j});k.place('dot',{x:-1.35,z:.5,s:.95,ry:.12,...o,armL:t<m?'hip':'wide',armR:t<m?'hip':'wide',hop:j*.8});k.shot({at:[0,2.35,0],h:k.lerp(k.lerp(10.4,9.9,(t-c)/1.4),8.9,u),pitch:.04,up:.43,roll:-.03*u})}
    else{k.set('butter');const q=(t-d)/1.6;k.place('dot',{s:1.1,mood:'flat',armL:'down',armR:'down',look:0});k.shot({at:[0,2.15,0],h:k.lerp(6.4,4.6,k.smooth(q)),pitch:.03,up:.43})}}},
  // ---- the family group chat ----
  chat:{at(k,t,L){const s1=k.seg(1).t0-.12,s2=k.seg(2).t0-.12,R=k.seg(2).t1+.16,la=k.at('laugh')-.12;
    if(t<s1){k.set('sky');const n=t>la;k.use('phone',n?'phoneD':'phoneC',{x:1.05,y:4.15+(n?.1*Math.sin(t*40)*Math.max(0,1-(t-la)/.6):0),z:-.9,ry:-.16,rz:.02*Math.sin(t*2),s:1.18*(n?1+.05*k.hit(t,la,.3):k.pop(L/.35+.4))},{w:2.75,h:5.02,tex:n?'chat2':'chat1'});k.place('boyd',{x:-1.35,z:1.0,ry:k.lerp(.4,.1,k.smooth((t-la)/.3)),s:.92,mood:n?'shocked':'worried',armL:'hip',armR:'front',look:n?.5:.9,looky:.6});k.shot({at:[.1,3.6,0],h:k.lerp(12.2,11.5,L/3.2),pitch:.06,up:.43})}
    else if(t<s2){k.set('pink');const w=.5+.5*Math.sin(t*19),v=.5+.5*Math.sin(t*17+2);k.place('lorraine',{x:-1.75,z:-1.0,s:.86,ry:.2,mood:'happy',eyes:'smile',open:.35+.5*w,armL:'cheek',armR:'chest',tip:-.06*w,hop:.1*w});k.place('nana',{x:1.75,z:-.6,s:1.0,ry:-.2,mood:'happy',eyes:'smile',open:.3+.5*v,armL:'chest',armR:'front',tip:-.05*v,hop:.1*v});k.place('walt',{x:0,z:.5,s:.92,mood:'flat',armL:'hip',armR:'chest'});[[-1.75,6.7,.18,0],[1.75,6.0,-.16,.18],[.15,7.35,.04,.36]].forEach(([x,y,r,d],i)=>k.use('ha','ha'+i,{x,y:y+.12*Math.sin(t*9+i*2),z:-1.4,rz:r,s:.86*k.pop((t-s1-d)/.25)}));k.shot({at:[0,4.0,0],h:k.lerp(11.0,10.4,(t-s1)/1.6),pitch:.04,up:.43})}
    else if(t<R){k.set('sky');const q=k.smooth((t-s2)/2.6);k.use('phone','phoneE',{x:.95,y:4.15,z:-.9,ry:-.14,rz:.02*Math.sin(t*2),s:1.2},{w:2.75,h:5.02,tex:'chat3'});k.place('boyd',{x:-1.35,z:1.0,ry:.42,s:.92,mood:'happy',armL:'front',armR:'front',look:.9,looky:.7,lean:-.05*q});k.shot({at:[.1,3.6,0],h:k.lerp(11.8,11.0,q),pitch:.06,up:.43})}
    else{k.set('butter');const b=k.hit(t,R,.3);k.use('frame','frame2',{x:0,y:4.0,z:0,s:1+.05*b},{w:5.2,h:4.2,tex:'edit'});const zz=k.smooth((t-R-.3)/.22);k.shot({at:[1.15*zz,k.lerp(4.0,4.35,zz),0],h:k.lerp(11.4,7.2,zz),pitch:.02,up:.43,roll:.01*b*Math.sin(t*80)})}}},
  // ---- the fix ----
  fix:{at(k,t,L){k.set('butter');const s1=k.seg(1).t0-.12,q=t>s1,z=k.smooth((t-s1)/.35);k.use('stool','stool4',{x:k.lerp(-.2,-1.45,z),y:-.15,z:1.5,s:.95});if(q)k.use('stool','stool5',{x:1.4,y:-.15,z:1.9,s:.9*k.pop((t-s1+.1)/.3)});k.use('frame','frame3',{x:0,y:5.75,z:-1.7,rz:.01*Math.sin(t*2)},{w:5.2,h:4.2,tex:'edit'});
    k.place('boyd',{x:k.lerp(-.2,-1.45,z),y:.66,z:1.5,s:.78,ry:.05+.1*z,mood:'shocked',armL:'wide',armR:'wide',aimL:[0,.12*Math.sin(t*3),0],look:q?.7:0,looky:q?0:.5*k.hit(t,s1-1.7,.5),open:0});
    if(t>s1-.15)k.place('dot',{x:1.4,z:1.9,y:k.lerp(-3.4,.6,k.pop((t-s1+.15)/.3)),s:.88,ry:-.14,mood:'angry',armL:t>k.at('where')-.1?'point':'hip',armR:'hip',aimL:[.35,.8+.06*Math.sin(t*9),-.6],look:-.2,looky:.2});
    k.shot({at:[0,4.0,0],h:k.lerp(12.6,12.1,L/3),pitch:.05,up:.44})}},
  // ---- the honest part ----
  hurt:{at(k,t,L){k.set('sky');const b=k.at('But')-.12,c=k.at("I've")-.14,buzz=t>c?Math.max(0,Math.sin((t-c)*5.2)):0;
    if(t>=b&&t<c){k.place('boyd',{y:.62,s:1.05,mood:'sad',armL:'down',armR:'down',look:-.2,looky:-.4,tip:.04});k.shot({at:[0,2.7,0],h:k.lerp(7.2,6.0,k.smooth((t-b)/1.6)),pitch:.02,up:.43})}
    else{k.use('stool','stool3',{x:-.35,z:-.2,y:-.15,s:1.05});const far=k.smooth((t-c)/2.6);k.place('boyd',{x:-.35,y:.74,z:-.2,s:.98,ry:t<c?.12:-.22,mood:t<c?'flat':'sad',armL:'down',armR:'down',look:t<c?.3:-.7,looky:-.2,lean:.02});
     if(t>=c)k.place('dot',{x:-2.05,z:1.05,s:.8,ry:.5,mood:'worried',armL:'hip',armR:'wide',look:.6,looky:.5});
     k.use('phone','phoneD',{x:1.95+.05*buzz*Math.sin(t*70),y:1.2,z:1.3,ry:-.35,rx:-.12,s:.5,rz:.03*buzz*Math.sin(t*60)},{w:2.75,h:5.02,tex:'chat2'});
     k.shot({at:[0,2.75,0],h:t<c?k.lerp(11.0,10.5,L/2):k.lerp(10.6,11.8,far),pitch:.05,up:.43})}}},
  // ---- the verdict is yours ----
  verdict:{at(k,t,L){k.set('mint');const q=k.seg(1).t0-.15,e=k.seg(1).t1+.12,s=t<e-.2?0:t<e?k.smooth((t-e+.2)/.2):Math.max(0,1-(t-e)/.25),b=k.hit(t,e,.35);k.use('cake','cake',{y:-.15,z:-.55,s:[.9,.9*(1-.05*b),.9]});
    k.place('crumb',{y:2.14,z:-.55,s:1.08,ry:.05,mood:t<q?'calm':'sly',armL:t<q?'up':'high',armL2:'front',ak:t<q?1:t<e-.5?0:t<e-.2?k.smooth((t-e+.5)/.25):1-s,aimL:[-.2,-.1*s,.1],swing:-.5+1.6*s,armR:t<q?'chest':'wide'});if(b>.4)k.use('boom','boom',{x:-1.05,y:3.6,z:1.0,s:.5+.5*(1-b)});
    if(t<q)k.shot({at:[-.25,3.8,-.4],h:k.lerp(8.8,7.9,L/5),pitch:.05,up:.42});
    else{const u=k.pop((t-q)/.4);
     // the hosts on one side, everyone else squeezed together on the other
     k.place('boyd',{x:-2.65,y:1.8,z:-3.2,ry:.2,s:.92,mood:'worried',armL:'down',armR:'hip',look:.5});k.place('dot',{x:-2.2,z:1.3,ry:.24,s:.9,mood:'angry',armL:'hip',armR:'point',look:.6});
     k.S.riser.visible=true;k.place('walt',{x:1.5,y:1.8,z:-3.6,ry:-.08,s:.86,mood:'flat',armL:'down',armR:'hip',look:-.5});k.place('lorraine',{x:3.25,y:1.8,z:-3.0,ry:-.2,s:.86,mood:'smug',armL:'chest',armR:'hip',look:-.6,looky:-.3});k.place('nana',{x:2.7,z:-.2,ry:-.3,s:.9,mood:'calm',armL:'front',armR:'cheek',look:-.6});k.place('pip',{x:1.15,z:2.0,ry:-.1,s:.92,mood:'happy',armL:'up',armR:'hip',look:-.5,looky:.3});
     k.use('title','title2',{x:0,y:9.05,z:-1.2,s:u},{text:"WHO'S THE JERK?",from:9,w:7.6});k.shot({at:[0,3.75,-.4],h:k.lerp(15.3,14.7,(t-q)/4),pitch:.1,up:.47})}}},
 }};
