// The same moment in every style: the wedding cake's top tier has gone missing. It has not gone far.
function bunting(x0,y0,x1,y1,sag,n,off=0){const q=[];for(let i=0;i<=n;i++){const t=i/n;q.push([lerp(x0,x1,t),lerp(y0,y1,t)+sag*4*t*(1-t)])}stroke(q,6);for(let i=0;i<n;i++){const [a,b]=q[i],[c,d]=q[i+1],mx=(a+c)/2,my=(b+d)/2;shape([[a+8,b+4,1],[c-8,d+4,1],[mx,my+88,1]],['b1','b2','b3','b4'][(i+off)%4],{lw:5})}}
function tier(x,y,w,h,k='cake'){const r=w*.07;shape([[x-w/2,y,1],[x,y+r],[x+w/2,y,1],[x+w/2,y+h,1],[x,y+h+r],[x-w/2,y+h,1]],k,{lw:8});const n=Math.round(w/44),d=[[x-w/2-8,y-6]];for(let i=0;i<=n;i++){const u=i/n,X=x-w/2+u*w,b=y+r*4*u*(1-u);d.push([X-9,b+34+18*hsh(i,w)],[X+9,b+34+18*hsh(i,w)]);if(i<n)d.push([X+w/n/2,b+14])}d.push([x+w/2+8,y-6]);const top=[];for(let i=0;i<=6;i++){const a=i/6*Math.PI;top.push([x+Math.cos(a)*(w/2+6),y-6-Math.sin(a)*r*1.1])}shape([...d,...top],'icing',{lw:7})}
// what each style does with the empty tablecloth
function cloth(p){
 if(p===PENS.marker){for(let r=0;r<5;r++)for(let i=0;i<10;i++)if((r+i)%2)shape([[i*124-60,1560+r*90,1],[i*124+64,1560+r*90,1],[i*124+64,1650+r*90,1],[i*124-60,1650+r*90,1]],'cloth3',{lw:0,flat:1,tight:1})}
 if(p===PENS.water){for(const [x,y,s,k] of [...Array(20)].map((_,i)=>[70+(i%5)*235+hsh(i,2)*34+(Math.floor(i/5)%2)*100,1590+Math.floor(i/5)*98+hsh(i,4)*22,.62+.14*hsh(i,6),['dress','b1','b3','dress2'][(i*3+Math.floor(i/5))%4]]))at(x,y,s,x,()=>{for(const a of [-.6,.5])shape([[0,20],[a*60,56],[a*96,40],[a*50,24]],'suit',{lw:3});for(let i=0;i<5;i++){const a=i/5*6.28;shape(ell(Math.cos(a)*24,Math.sin(a)*24,17,17,7),k,{lw:3,flat:1})}shape(ell(0,0,11,11,6),'b1',{lw:3,flat:1})})}
 if(p===PENS.pad){at(150,1600,1,-.03,()=>{letters('JERK',0,0,54,9,{});for(let j=0;j<2;j++){for(let i=0;i<4;i++)stroke([[200+j*110+i*20,-4],[204+j*110+i*20,58]],6);stroke([[190+j*110,48],[276+j*110,8]],6)}letters('NOT THE JERK',0,92,54,9,{});const q=textW('NOT THE JERK',54)+34;for(let i=0;i<2;i++)stroke([[q+i*22,88],[q+4+i*22,150]],6)});
  for(const r of [96,90,99]){g.globalAlpha=.16;g.fillStyle='#8a4a12';const q=wob(ell(880,1720,r,r*.97,40),3,60,r);g.lineWidth=7;g.strokeStyle='#8a4a12';trace(g,q);g.stroke();g.globalAlpha=1}}
 if(p===PENS.court){for(const [x,d] of [[90,-60],[250,-24],[430,14],[640,-18],[820,30],[1000,60]])stroke([[x,1550],[x+d*.4,1660],[x+d,1800]],7,'cloth3')}}
function heart(x,y,s,k='cherry'){at(x,y,s,0,()=>shape([[0,10],[16,-10],[34,2],[26,26],[0,48,1],[-26,26],[-34,2],[-16,-10]],k,{lw:5}))}
function scene(){uid=0;const p=P;p.paper();
 // wall
 if(p===PENS.marker){for(let x=-20;x<W;x+=150)shape([[x,-20,1],[x+74,-20,1],[x+70,1300,1],[x-4,1300,1]],'wall2',{lw:0,flat:1,tight:1})}
 if(p===PENS.water){shape([[-30,470],[200,430],[520,452],[860,420],[1110,460],[1110,1330],[-30,1330]],'wall',{lw:0,open:1})}
 if(p===PENS.court){for(const [q,k,a] of [[[[-60,392,1],[300,372],[700,384],[1140,366,1],[1140,1330,1],[-60,1330,1]],'wall',.7],[[[150,560],[420,470],[700,470],[960,600],[1010,900],[980,1260],[120,1260],[90,860]],'wall2',.5]])shape(q,k,{lw:0,open:1,flat:1,soft:a})}
 if(p===PENS.pad){for(const [a,b] of [[60,150],[930,1020]])for(let y=560;y<1100;y+=170){stroke([[a,y],[a+20,y-16],[b-12,y-8]],2)}}
 bunting(-40,352,520,404,46,5);bunting(520,404,1120,348,40,5,3);
 // back row
 at(248,668,.95,-.05,()=>{lorHairBack();lorBody();lorPearls();lorHead();limb([[196,330],[190,250],[128,196]],62,46,'lor');handFist(96,184,.92,-.5,'lor')});
 at(792,640,.95,.035,()=>{waltBody();waltHead();limb([[190,96],[190,140],[191,176]],40,44,'walt');limb([[150,330],[206,256],[191,146]],78,60,'suit');
  at(196,34,1,.12,()=>{shape(box(-7,-84,14,180),'metal',{lw:5});for(const x of [-22,0,22])shape(box(x-5,-134,10,48),'metal',{lw:4});shape([[-32,-92],[0,-82],[32,-92],[28,-74],[0,-62],[-28,-74]],'metal',{lw:5});shape([[-42,-172,1],[40,-180,1],[46,-122,1],[-38,-114,1]],'cake',{lw:6});shape([[-48,-178,1],[44,-188,1],[48,-160],[26,-150],[8,-164],[-14,-146],[-30,-160],[-46,-150]],'icing',{lw:5})});handFist(192,106,.86,.1,'walt')});
 // front row, behind the table
 at(228,1062,.95,-.04,()=>{dotVeil();dotBody()});
 at(856,1056,.95,.03,()=>{boydHairBack();boydBody()});
 shape([[-160,1276,1],[540,1264],[1240,1276,1],[1240,2060,1],[-160,2060,1]],'cloth',{lw:9});{const e=[[-40,1350]];for(let i=0;i<=9;i++)e.push([-10+i*124,1390],[52+i*124,1352,1]);stroke(e,5)}
 cloth(p);
 tier(540,1142,322,136);tier(540,1018,222,118);for(const [x,y] of [[412,1206],[476,1222],[540,1228],[604,1222],[668,1206]])heart(x,y,.6);
 for(const [x,y,r] of [[462,1010,9],[612,1004,11],[640,1014,7],[436,1020,6]])shape(ell(x,y,r,r*.8,6),'crumb',{lw:3,tight:1});
 at(532,848,.92,0,()=>crumb({talk:1}));
 // Dot: the bride, slamming one hand down and pointing with the other
 at(228,1062,.95,-.04,()=>{limb([[-112,190],[-170,232],[-150,262]],54,44,'dot');shape([[-60,116],[-116,118],[-150,154],[-132,204],[-84,212],[-52,172]],'white',{lw:7});handFist(-140,262,.95,-.1,'dot');
  limb([[84,172],[150,172],[214,120]],50,34,'dot');shape([[52,120],[104,114],[136,146],[120,196],[72,204],[44,170]],'white',{lw:7});handPoint(238,104,.9,-.3,'dot');dotHead({scream:1})});
 // Boyd: caught holding the missing tier
 at(856,1056,.95,.03,()=>{boydHead();drop(-160,-64,1.1);drop(-184,-12,.8);
  at(0,262,1,-.05,()=>{tier(0,-36,214,96);for(const x of [-70,-26,26,70])shape(ell(x,46-Math.abs(x)*.05,11,10,7),'cherry',{lw:4,tight:1});shape([[-66,-60,1],[-62,-24],[-40,-30,1],[-30,4],[-8,-14,1],[14,12],[32,-14,1],[56,-6],[60,-34,1],[74,-44],[72,-64,1],[0,-72]],'crumb',{lw:7})});
  for(const e of [-1,1])shape([[e*176,166],[e*214,160],[e*246,190],[e*264,262],[e*258,326],[e*214,342],[e*124,330],[e*120,276],[e*176,272],[e*194,258,1],[e*176,214]],'boyd',{lw:9});handFist(-112,292,1,1.35,'boyd');handFist(112,290,1,-1.35,'boyd');heart(214,204,.62)});
 // words
 const mk=p===PENS.marker,pd=p===PENS.pad,ct=p===PENS.court;
 {const z=100,ls=mk?.27:.2,tw=textW('AM I THE JERK?',z,ls),k=(mk?852:870)/tw*z,x2=78+textW('AM I THE ',k,ls)+k*ls;if(pd){g.save();g.globalCompositeOperation='multiply';g.fillStyle=p.col.hP;g.globalAlpha=.55;trace(g,ribbon(wob([[x2-20,250],[(x2+940)/2,243],[970,250]],5,80,3,false),130,5,{taper:0,vary:.06}));g.fill();g.restore()}
 say('AM I THE',78,190,k,pd?23:mk?18:21,{c:'title',ls});say('JERK?',x2,190,k,pd?25:mk?19:22,{c:mk||ct?'frame':'title',ls})}
 say('BOYD ATE THE TOP TIER.',500,1440,74,mk?12:11,{c:mk?'title':'cap',al:'center',max:820,bounce:.03});
 p.finish()}
function draw(style,seed=1){P=PENS[style];SEED=seed;M=[1,0,0,1,0,0];g.globalAlpha=1;g.globalCompositeOperation='source-over';scene();return cv.toDataURL('image/jpeg',.93).slice(23)}
