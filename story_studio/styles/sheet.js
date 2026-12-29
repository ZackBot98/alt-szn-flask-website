// node sheet.js [style,style] [seed]  -> out/style-<name>.jpg
const {chromium}=require('playwright'),fs=require('fs'),R=__dirname,rd=f=>fs.readFileSync(R+'/'+f,'utf8');
(async()=>{const which=(process.argv[2]||'marker,water,pad,court').split(','),seed=+(process.argv[3]||1);fs.mkdirSync(R+'/out',{recursive:true});const b=await chromium.launch(),p=await b.newPage();p.on('pageerror',e=>console.error('PAGE ERROR',e.message));p.on('console',m=>console.log(m.text()));
 await p.goto('file://'+R+'/page.html');await p.addScriptTag({content:['draw.js','pens.js','cast.js','scene.js'].map(rd).join('\n')+'\nwindow.draw=draw'});
 for(const s of which){const t=Date.now(),d=await p.evaluate(([s,n])=>draw(s,n),[s,seed]);fs.writeFileSync(`${R}/out/style-${s}${seed>1?'-'+seed:''}.jpg`,Buffer.from(d,'base64'));console.log(s,Date.now()-t,'ms')}await b.close()})();
