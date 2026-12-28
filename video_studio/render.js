// node render.js <slug> still t1,t2,...   |   node render.js <slug> frames
const {chromium}=require('playwright'),fs=require('fs'),path=require('path');
const [,,slug,mode,arg]=process.argv,FPS=30,R=__dirname,O=path.join(R,'out',slug),V=path.join(R,'videos',slug),rd=f=>fs.readFileSync(f,'utf8');
const tim=JSON.parse(rd(O+'/timing.json')),dp=V+'/data.json',data=fs.existsSync(dp)?JSON.parse(rd(dp)):{};
const scenes=rd(V+'/scenes.js'),season=/look:\s*'season'/.test(scenes),GL=season?rd(R+'/brand/source/glyphs.json'):'null';
async function open(){const b=await chromium.launch(),p=await b.newPage();p.on('pageerror',e=>{console.error('PAGE ERROR',e.message);process.exit(1)});await p.goto('file://'+R+'/page.html');
 await p.evaluate(async([t,d,s,gl])=>{window.TIM=t;window.DATA=d;window.GLYPHS=JSON.parse(gl);if(s)await Promise.all(['900 60px Besley','600 30px "Libre Franklin"','800 60px "Libre Franklin"'].map(f=>document.fonts.load(f)));await Promise.all(['500 30px Inter','600 30px Inter','700 30px Inter','600 60px "Inter Display"','700 60px "Inter Display"','800 60px "Inter Display"'].map(f=>document.fonts.load(f)))},[tim,data,season,GL]);
 await p.addScriptTag({content:rd(R+'/kit.js')+'\n'+(season?rd(R+'/season.js')+'\n':'')+scenes+'\nwindow.shot=(t,q)=>{render(t);return cv.toDataURL("image/jpeg",q).slice(23)}'});return [b,p]}
(async()=>{if(mode==='still'){fs.mkdirSync(O+'/still',{recursive:true});const [b,p]=await open();let i=0;for(const t of arg.split(','))fs.writeFileSync(`${O}/still/${String(i++).padStart(2,'0')}.jpg`,Buffer.from(await p.evaluate(t=>shot(t,.88),+t),'base64'));return b.close()}
 const N=Math.ceil(tim.dur*FPS),K=+(process.env.K||4),dir=O+'/frames';fs.rmSync(dir,{recursive:true,force:true});fs.mkdirSync(dir,{recursive:true});let next=0;
 await Promise.all([...Array(K)].map(async()=>{const [b,p]=await open();for(;;){const s=next;next+=20;if(s>=N)break;for(let i=s;i<Math.min(N,s+20);i++)fs.writeFileSync(`${dir}/${String(i).padStart(5,'0')}.jpg`,Buffer.from(await p.evaluate(t=>shot(t,.95),i/FPS),'base64'))}await b.close()}));console.log(slug,N,'frames')})();
