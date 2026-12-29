// node sheet.js [style,style] -> ../out/more-<name>.jpg
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),R=__dirname,rd=f=>fs.readFileSync(path.join(R,f),'utf8');
const all=['crayon','medieval','midcentury','kawaii','linocut','comic','gag','chalk'].filter(n=>fs.existsSync(`${R}/${n}.js`));
(async()=>{const which=process.argv[2]?process.argv[2].split(','):all,seed=+(process.argv[3]||1);fs.mkdirSync(R+'/../out',{recursive:true});const b=await chromium.launch(),p=await b.newPage();p.on('pageerror',e=>console.error('PAGE ERROR',e.message));
 await p.goto('file://'+R+'/../page.html');await p.addScriptTag({content:['../draw.js','../pens.js','kit.js',...all.map(n=>n+'.js')].map(rd).join('\n')+'\nwindow.drawMore=drawMore'});
 for(const s of which){const t=Date.now();try{const d=await p.evaluate(([s,n])=>drawMore(s,n),[s,seed]);fs.writeFileSync(`${R}/../out/more-${s}.jpg`,Buffer.from(d,'base64'));console.log(s,Date.now()-t,'ms')}catch(e){console.error(s,e.message.split('\n').slice(0,3).join(' | '))}}await b.close()})();
