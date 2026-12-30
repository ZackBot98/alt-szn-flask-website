// The toilet paper standoff. Every event follows the post; the jokes are ours. t = seconds in the video, L = seconds into the scene.
// The cast plays four roommates: Boyd = the one who runs the place and tells it, Walt = the one who stops paying, Dot and Milo = the other two.
const PI=Math.PI;
const ribbon=(k,t,y,z)=>{for(let i=0;i<4;i++)k.use('roll','rb'+i,{x:(i-1.5)*2.3,y:y+.1*Math.sin(t*2+i),z,s:.6,rz:.15*Math.sin(t*1.5+i)})};
const goods=(k,t0,t)=>[['roll','g0',-2.55,1.0,.95],['soap','g1',-1.2,1.35,.95],['jug','g2',.15,1.0,.9],['roll','g3',1.55,1.35,.85],['soap','g4',2.7,1.0,.9]].forEach(([n,key,x,z,s],i)=>k.use(n,key,{x,y:1.78,z,s:s*k.pop((t-t0[i])/.3)}));
export const story={based:'setup',
 roles:{boyd:'runs the apartment',walt:'the roommate',dot:'also lives here'},noTag:['hook'],
 async prep(k){const O=k.O,line=(g,s,x,y,z,c='#2b1b33')=>O.text(g,s,x,y,z,{c,w:z*.17});
  k.canvas('list',620,1900,(g,w,h)=>{g.fillStyle='#fffdf8';g.fillRect(0,0,w,h);O.mid(g,'THE LIST',w/2,130,96,{c:'#e8323f',w:16});['TOILET PAPER','HAND SOAP','DISH PODS','DETERGENT','CLEANING STUFF'].forEach((s,i)=>{g.fillStyle='#8fbf6a';g.beginPath();g.arc(62,352+i*150,17,0,7);g.fill();line(g,s,100,326+i*150,s.length>12?42:50)});O.mid(g,'THAT IS IT.',w/2,1090,58,{c:'#6f5f86',w:10});O.mid(g,'SERIOUSLY.',w/2,1200,58,{c:'#6f5f86',w:10});g.setLineDash([18,14]);g.strokeStyle='#e3d6e6';g.lineWidth=6;for(const y of [270,1300]){g.beginPath();g.moveTo(20,y);g.lineTo(w-20,y);g.stroke()}});
  ['BOYD','WALT','DOT','MILO'].forEach((n,i)=>k.canvas('n'+i,340,92,(g,w,h)=>{g.fillStyle=['#ff8a4a','#a4dc79','#ffc531','#8fe3e8'][i];g.fillRect(0,0,w,h);O.mid(g,n,w/2,20,54,{c:'#2b1b33',w:10})}));
 },
 scenes:{
  hook:{at(k,t,L){k.set('mint');const u=k.pop(L/.5+.55),z=k.smooth(L/4);k.use('title','title1',{x:0,y:9.0,z:-1.2,rz:.004*Math.sin(t*2)},{text:'AM I THE JERK?',from:9,w:6.6});
    const r=k.at('toilet')-.15,g=k.pop((t-r)/.3);k.use('stool','stool',{x:-1.6,y:-.15,z:.8,s:1.0});k.place('boyd',{x:-1.6,y:.7,z:.8,ry:.3,s:.92,mood:'angry',armL:'hip',armR:'front',look:.6,looky:.3});k.on('boyd',k.use('roll','hug'),[1.0,.62,1.6],{s:1.1*(1+.15*k.hit(t,r+.1,.3)),rz:-.1});
    k.place('walt',{x:1.75,z:-1.0,ry:-.3,s:.95,mood:'flat',armL:'front',armL2:'down',armR:'down',ak:g,aimL:[-.35,.1,.3],look:-.8,looky:-.7,lean:.03});k.use('nope','nope',{x:.9,y:1.9,z:2.3,s:0});
    k.shot({at:[0,4.35,0],h:k.lerp(13.4,12.9,z),pitch:.04,up:.455})}},
  // ---- how the apartment works ----
  setup:{at(k,t,L){const i0=k.at('I')-.1,e=k.at('Everyone')-.12,tw=k.at('Twenty')-.1;
    if(t<i0){k.set('sky');const h=i=>.2*Math.max(0,Math.sin(Math.min(1,Math.max(0,(L-.1-i*.12)/.3))*PI));k.use('sofa','sofa',{x:0,y:-.15,z:-.5,s:1.0});[['boyd',-1.75,.75,.35,.68],['dot',-.55,.75,.6,.68],['milo',.6,.7,.4,.66],['walt',1.75,.45,.1,.66]].forEach(([id,x,y,z,s],i)=>k.place(id,{x,y:y+h(i),z,s,mood:id==='walt'?'flat':'happy',armL:'down',armR:i===0?'up':'down',ry:-x*.05}));k.shot({at:[0,2.9,0],h:k.lerp(11.4,10.6,L/2.4),pitch:.05,up:.45})}
    else if(t<e){k.set('peach');const s=k.at('stuff')-.1,z=k.smooth((t-s)/.4);k.use('table','table',{z:.6});goods(k,[k.at('Toilet')-.05,k.at('hand')-.05,k.at('detergent')-.05,k.at('Toilet')+.18,k.at('hand')+.3],t);k.place('boyd',{x:0,y:1.4,z:-1.1,s:1.05,mood:'happy',mood2:'smug',mk:1-z,armL:'wide',armR:t<s?'up':'wide',lean:.04*Math.sin(t*3)});k.shot({at:[0,3.6,0],h:k.lerp(11.0,10.2,(t-i0)/5.5),pitch:.09,up:.44})}
    else{k.set('butter');const q=k.pop((t-tw)/.3);[['milo',-1.95,.7,.8],['dot',0,1.2,.8],['walt',2.0,.2,.78]].forEach(([id,x,z,s],i)=>{const g=k.smooth((t-e-.1-i*.14)/.3);k.place(id,{x,z,s,y:-.15,ry:-x*.08,mood:id==='walt'?'flat':'happy',armL:'down',armR:'front',aimR:[0,.35*g,.2*g],look:-x*.1,looky:-.4});if(g>0)k.on(id,k.use('bill','bill'+i),{milo:[.05,1.55,1.75],dot:[.05,1.0,1.8],walt:[.05,2.4,1.85]}[id],{s:.72*g,rz:.12*Math.sin(t*4+i)})});k.S.riser.visible=true;k.place('boyd',{x:0,z:-3.0,y:1.8,s:1.0,mood:'happy',eyes:t>tw?'smile':'open',armL:'up',armR:'up',hop:.08*Math.abs(Math.sin(t*7))});k.shot({at:[0,3.3,0],h:k.lerp(12.4,11.6,(t-e)/3),pitch:.06,up:.45})}}},
  // ---- the announcement ----
  quit:{at(k,t,L){const s1=k.seg(1).t0-.14,a=k.at('announcement')-.25;
    if(t<s1){k.set('pink');k.place('boyd',{x:-1.35,z:.9,s:.9,ry:.3,mood:'happy',mood2:'worried',mk:1-k.smooth((t-a)/.3),armL:'hip',armR:'down',look:.8,looky:.5});const u=k.smooth((L-.2)/.8);k.use('podium','podium',{x:1.45,y:k.lerp(-4,-.15,k.pop((L-.1)/.4)),z:.3,s:.82});k.place('walt',{x:k.lerp(5.5,1.45,u),z:-.9,s:.92,mood:'flat',ry:-.1,armL:'front',armR:'front',hop:.1*Math.abs(Math.sin(t*9))*(1-u)});k.shot({at:[0,3.4,0],h:k.lerp(11.4,10.6,L/2.6),pitch:.05,up:.44})}
    else{k.set('pink');k.use('podium','podium',{y:-.15,z:1.0,s:1});k.place('walt',{y:.35,z:-.6,s:1.05,mood:'flat',armL:'front',armR:t>k.at('contributing')-.1?'chest':'front',lean:.012*Math.sin(t*2)});k.shot({at:[0,4.15,0],h:k.lerp(9.6,7.9,k.smooth((t-s1)/3)),pitch:.03,up:.44})}}},
  // ---- reason one ----
  why:{at(k,t,L){const s1=k.seg(1).t0-.12;
    if(t<s1){k.set('mint');k.place('boyd',{s:1.15,mood:'shocked',armL:'wide',armR:'wide',hop:.15*Math.abs(Math.sin(t*8))});k.shot({at:[0,2.4,0],h:k.lerp(7.4,6.6,L/1),pitch:.03,up:.44})}
    else{k.set('pink');const q=k.at('transparency')-.1;k.use('podium','podium',{x:.1,y:-.15,z:1.0,s:1});k.place('walt',{y:.35,z:-.6,s:1.05,mood:'flat',mood2:'sly',mk:1-k.smooth((t-q)/.4),armL:'front',armR:'up',aimR:[-.1,-.2,.3],tip:.02});k.shot({at:[0,4.35,0],h:k.lerp(7.8,6.6,(t-s1)/2.6),pitch:.02,up:.45})}}},
  // ---- the list ----
  list:{at(k,t,L){k.set('butter');const r=k.at('I')-.15,u=k.smooth((t-r)/1.1),m=k.at('list')-.1;
    if(t<r){k.place('boyd',{s:1.12,mood:'angry',armL:'wide',armR:'front',hop:.1*Math.abs(Math.sin(t*9))});k.on('boyd',k.use('roll','hug'),[.05,.1,1.8],{s:1});k.shot({at:[0,2.45,0],h:k.lerp(8.2,7.6,L/1.3),pitch:.04,up:.44})}
    else{const H=9.2;k.use('scroll','scroll',{x:.95,y:8.0,z:-.2,s:1},{h:H,tex:'list'});const sc=k.S.made.scroll.children[1];sc.scale.y=Math.max(.05,u);k.place('boyd',{x:-1.85,z:1.3,s:.86,ry:.35,mood:'angry',armL:'hip',armR:'point',aimR:[.1,.5+.1*Math.sin(t*9),-.4],look:.8,looky:.6});k.shot({at:[.1,k.lerp(5.0,4.5,u),0],h:k.lerp(12.2,12.8,u),pitch:.04,up:.46})}}},
  // ---- reason two ----
  afford:{at(k,t,L){const s1=k.seg(1).t0-.12;
    if(t<s1){k.set('mint');const p=k.smooth((L-.9)/.4);k.place('boyd',{x:-1.3,z:.8,s:.98,ry:.25*p,mood:'flat',armL:'hip',armR:'hip',look:.8*p,looky:.4*p});k.place('walt',{x:k.lerp(5,1.6,p),z:-.8,s:.95,ry:-.2,mood:'flat',armL:'down',armR:'up',look:-.5});k.shot({at:[0,3.35,0],h:k.lerp(10.8,10.2,L/2),pitch:.04,up:.44})}
    else{k.set('sky');const a=k.at('afford')-.1,f=t>a;k.place('walt',{s:1.05,mood:'flat',mood2:'worried',mk:.55,armL:'front',armR:'front',lean:.01});k.on('walt',k.use('mug','cup'),[0,1.5,1.95],{s:.8});if(f){const q=(t-a),x=.95*q;k.use('bat','moth',{x:.95+x,y:2.7+1.7*q+.15*Math.sin(t*14),z:1.9,s:.3,rz:.3*Math.sin(t*12)})}k.shot({at:[0,3.85,0],h:k.lerp(8.6,7.9,(t-s1)/2),pitch:.03,up:.44})}}},
  // ---- the rule ----
  rule:{at(k,t,L){k.set('peach');const b=k.at('But')-.12,w=k.at('If')-.1,n=k.at('using')-.3;
    if(t<b){const f=k.at('Fine')-.1,z=k.smooth((t-f)/.12);k.place('boyd',{s:1.15,mood:'worried',mood2:'angry',mk:1-z,armL:z>.5?'wide':'hip',armR:z>.5?'wide':'hip',hop:.25*Math.max(0,Math.sin(Math.min(1,Math.max(0,(t-f)/.3))*PI))});k.shot({at:[0,2.4,0],h:k.lerp(7.8,6.8,z),pitch:.03,up:.44})}
    else if(t<w){const h=k.at('everybody')-.1;k.place('boyd',{x:-2.1,z:1.0,s:.82,ry:.3,mood:'calm',armL:'hip',armR:'point',aimR:[.1,.35,-.3],look:.6});[['dot',-.1,-.9,.82],['milo',1.6,-.4,.82],['walt',2.6,-2.2,.85]].forEach(([id,x,z,s],i)=>k.place(id,{x,z,s,ry:-x*.08,mood:id==='walt'?'flat':'happy',armL:'down',armR:id!=='walt'&&t>h?'up':'down',tip:id!=='walt'?.06*Math.max(0,Math.sin((t-b)*9)):0,look:-.5}));k.shot({at:[0,3.2,0],h:k.lerp(11.4,10.8,(t-b)/2),pitch:.05,up:.44})}
    else{const u=k.pop((t-n)/.3);k.use('stool','stool',{x:1.2,y:-.15,z:1.0,s:1.1});k.use('roll','big',{x:1.2,y:.78,z:1.0,s:1.45});k.place('boyd',{x:-1.35,z:.6,s:.98,ry:.25,mood:'angry',armL:'hip',armR:'point',aimR:[.2,.05+.08*Math.sin(t*9),.1],look:.5});if(u>.01)k.use('nope','nope',{x:1.2,y:1.5,z:2.2,s:.85*u});k.shot({at:[0,2.75,0],h:k.lerp(9.8,9.2,(t-w)/3),pitch:.05,up:.44})}}},
  // ---- the loophole ----
  hoard:{at(k,t,L){k.set('sky');const u=k.at('until')-.2,e=k.seg(0).t1+.1;
    if(t<u){k.place('walt',{x:0,s:1.02,mood:'flat',armL:'front',armR:'front',aimL:[.1,.35,.1],aimR:[-.1,.35,.1]});[0,1,2,3].forEach(i=>k.on('walt',k.use('roll','hr'+i),[[-.72,1.1,1.6],[.72,1.1,1.6],[0,1.15,1.95],[0,2.0,1.7]][i],{s:.8*k.pop((L-.1-i*.28)/.25)}));k.shot({at:[0,3.2,0],h:k.lerp(9.4,8.8,L/2),pitch:.04,up:.44})}
    else{// it is not going to run out soon
     const rows=[7,6,5,4,3,2],z=k.smooth((t-u)/.5);k.use('rolls','fort',{x:0,y:-.15,z:.4,s:.92},rows);const p=k.smooth((t-e)/.35)*(1-k.smooth((t-e-1.05)/.25));k.place('walt',{x:0,y:k.lerp(.9,2.3,z),z:-1.9,s:.98,mood:'flat',look:-.5*p+0,looky:-.2,armL:'down',armR:'down'});if(p>0)k.use('roll','top',{x:0,y:5.62+.1*(1-p),z:.4,s:.92*p});k.shot({at:[0,4.0,0],h:k.lerp(8.6,14.2,z),pitch:.07,up:.46})}}},
  // ---- in his defense ----
  rolls:{at(k,t,L){const s1=k.seg(1).t0-.12;
    if(t<s1){k.set('mint');const f=k.at('few')-.1;k.place('dot',{x:-.65,s:1.12,ry:.12,mood:'calm',armL:'hip',armR:'point',aimR:[.2,-.05,.1],look:.5,looky:-.2,lean:.02*Math.sin(t*3)});k.use('stool','stool',{x:1.75,y:-.15,z:.6,s:.8});[[1.4,.52,.7],[2.1,.52,.6],[1.75,1.2,.6]].forEach(([x,y,z],i)=>k.use('roll','fw'+i,{x,y,z,s:.62*k.pop((t-f-i*.15)/.25)}));k.shot({at:[.3,2.75,0],h:k.lerp(9.0,8.5,L/3),pitch:.05,up:.44})}
    else{k.set('pink');k.place('walt',{s:1.05,mood:'smug',armL:'hip',armR:'chest',tip:.03});k.shot({at:[0,4.2,0],h:k.lerp(7.2,6.4,(t-s1)/1.4),pitch:.02,up:.45})}}},
  // ---- no room ----
  space:{at(k,t,L){const n=k.at("There's")-.12,w=k.at('We')-.12;
    if(t<n){k.set('butter');k.use('rolls','pile',{x:1.6,y:-.15,z:.2,s:.62},[4,3,2,1]);k.place('boyd',{x:-1.3,z:.8,s:1.0,ry:.25,mood:'worried',armL:'hip',armR:'point',aimR:[.2,0,-.1],look:.7});k.shot({at:[0,2.75,0],h:k.lerp(9.6,9.0,L/2),pitch:.05,up:.44})}
    else{k.set('peach');const s=k.at('two')-.15,z=k.smooth((t-w)/.5);k.use('cupboard','cup4',{x:.55,y:-.15,z:-1.2,s:1.12},{tex:['n0','n1','n2','n3']});[['jug','c0',-1.35,4.0,.8],['soap','c1',-.35,4.0,.95],['roll','c2',1.3,4.0,.85],['roll','c3',2.3,4.0,.85],['roll','c3b',1.8,4.85,.8],['soap','c4',-1.3,.4,1.0],['roll','c5',-.4,.4,.95],['jug','c6',1.4,.4,.85],['roll','c7',2.4,.4,.85]].forEach(([p,key,x,y,sc],i)=>k.use(p,key,{x:x+.02*Math.sin(t*20+i)*(1-z),y,z:-1.1,s:sc},p==='soap'?(i%2?'#ff9fc0':'#7fd0c4'):undefined));k.place('boyd',{x:-2.1,z:1.5,s:.85,ry:.3,mood:'worried',mood2:'angry',mk:1-z,armL:'hip',armR:'point',aimR:[.1,.4+.08*Math.sin(t*9),-.4],look:.7,looky:.4,hop:t>s?.1*Math.abs(Math.sin(t*8)):0});k.shot({at:[0,3.9,0],h:k.lerp(11.8,12.6,z),pitch:.04,up:.45})}}},
  // ---- the verdict is yours ----
  verdict:{at(k,t,L){k.set('mint');const v=k.at('Vote')-.1,u=k.pop(L/.4),e=k.seg(0).t1+.35,g=k.smooth((t-e)/.7);k.use('title','title2',{x:0,y:9.7,z:-1.2,s:u},{text:"WHO'S THE JERK?",from:9,w:7.2});
    k.S.riser.visible=true;k.place('dot',{x:-1.4,y:1.8,z:-3.0,s:.9,ry:.08,mood:'calm',look:.4,armL:'hip',armR:'down'});k.place('milo',{x:1.2,y:1.8,z:-3.1,s:.88,ry:-.08,mood:'worried',look:-.4,armL:'down',armR:'hip'});
    k.use('stool','stool',{x:0,y:-.15,z:1.2,s:1});k.use('roll','big',{x:k.lerp(0,1.25,g),y:k.lerp(.7,.95,k.smooth(g*2)),z:1.4,s:1.25,rz:-.15*g});
    k.place('boyd',{x:-2.35,z:.9,s:.88,ry:.25,mood:'angry',armL:t>v?'wide':'hip',armR:t>v?'point':'hip',aimR:t>v?[-.2,-.5+.1*Math.sin(t*9),.25]:null,look:t>e?.8:.3});
    // while everyone looks at you, a hand takes the roll
    k.place('walt',{x:2.45,z:.4,s:.86,ry:-.25,mood:'flat',look:g>0?-.8:-.2,armL:'front',armL2:'down',ak:k.smooth((t-e+.3)/.3),aimL:[k.lerp(-1.0,-.1,g),k.lerp(-.25,-.15,g),.45],armR:'down'});k.shot({at:[0,4.5,-.4],h:k.lerp(15.2,14.6,L/4.8),pitch:.07,up:.46})}},
 }};
