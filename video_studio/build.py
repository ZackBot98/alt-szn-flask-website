#!/usr/bin/env python3
"""Usage (run with .cache/venv/bin/python):
  build.py voice <slug>            script.txt -> narration, word timings, subtitles
  build.py preview <slug> [times]  contact sheet of stills (default: 12 evenly spaced)
  build.py final <slug>            render, encode, then check the result
  build.py check <slug>            transcribe narration and compare with the script
  build.py rules <slug>            check a video against the approved template (preview and final do this too)
  build.py lock                    accept template changes. ONLY when the owner has asked for a change to the look

script.txt: one line per sentence:  scene | gap_seconds | text
Use {shown=spoken} when the caption should differ from the voice: {$386 million=three hundred eighty-six million dollars}"""
import sys,os,re,json,subprocess,difflib,hashlib
import numpy as np
R=os.path.dirname(os.path.abspath(__file__));C=R+'/.cache';SR=24000;VOICE='af_heart';SPEED=1.07
# ---- the approved template: preview and final refuse a video that strays from it ----
LOCKED=['season.js','kit.js','render.js','page.html','build.py','brand/logo-animated.mp4']+[f'brand/endings/{c}.mp4' for c in('blue','teal','green','orange','yellow')]+['brand/source/glyphs.json','fonts/besley.woff2','fonts/libre-franklin.woff2']
COLORS='a9a3ea 7cb4f4 55cbc9 86d072 f6c52e ff7d47 211b45 ffffff fff 5b5677 c9c4ee d5d0f2 2d2656'.split()
BANNED={r'g\.font|fontFamily|\bInter\b':'sets its own font (use T, head and tag)',r'Gradient\(|shadow(Blur|Color)|\.filter\s*=':'uses a gradient, shadow or filter',r'strokeText|\bst:\s*\d':'outlines text',r'roundRect|\brr\(':'draws rounded boxes (use panel)',r'drawImage|new Image|fetch\(':'loads a picture',r'rgba?\(|hsla?\(':'uses a color outside the palette',r'function\s+(T|head|src|note|captions|render|endCard|bg|panel|tag|bars|coin|person|atm|phone|cube|block|column|waves)\b':'redefines a template function',r'\b(SZ|C|TYPES|INK|WHITE|SLATE)(\.\w+)?\s*=(?!=)|Object\.assign':'changes the template colors',r'VIDEO\.\w+\s*=(?!=)':'changes VIDEO while running',r'captions\(':'draws its own captions'}
def sha(f): return hashlib.sha256(open(f'{R}/{f}','rb').read()).hexdigest()
def lock(): open(R+'/template.lock','w').write(''.join(f'{sha(f)}  {f}\n' for f in LOCKED));print('template locked')
def kind(s):
    m=re.search(r"\btype:\s*'(\w+)'",open(f'{R}/videos/{s}/scenes.js',encoding='utf8').read());t=dict(re.findall(r"(\w+):'(\w+)'",re.search(r'const TYPES=\{(.*?)\}',open(R+'/season.js').read())[1]));return m and m[1],t
def rules(s):
    e=[];want=dict(reversed(l.split()) for l in open(R+'/template.lock'))
    e+=[f'{f} is not the approved version. Restore it: git checkout -- {f}' for f in LOCKED if not os.path.exists(f'{R}/{f}') or sha(f)!=want.get(f)]
    x=open(f'{R}/videos/{s}/scenes.js',encoding='utf8').read();ty,types=kind(s);sc=[p[0] for p in parse(s)]
    if not re.match(r"\s*const VIDEO=\{look:'season',type:'\w+',dark:\[[^\]]*\]\}",x): e.append("scenes.js must start with const VIDEO={look:'season',type:'...',dark:['...']} and nothing else inside the braces")
    if ty not in types: e.append(f'type must be one of {", ".join(types)}')
    d=re.search(r'dark:\s*\[([^\]]*)\]',x);d=re.findall(r"'([^']+)'",d[1]) if d else []
    if not 1<=len(d)<=2 or any(q not in sc for q in d): e.append('dark must name one or two scenes from the script')
    if sc[-1]!='end' or 'end' in d or not re.search(r'\bend\(t,L\)\{endCard\(',x): e.append("the last scene must be 'end', drawn with endCard, and not dark")
    e+=[f'scenes.js {why}' for p,why in BANNED.items() if re.search(p,x)]
    e+=[f'#{h} is not in the palette' for h in sorted({h.lower() for h in re.findall(r"['\"]#([0-9a-fA-F]{3,8})\b",x)}) if h not in COLORS]
    if e: sys.exit(f'{s} does not follow the approved template:\n  - '+'\n  - '.join(e))
    print(f'{s}: follows the template ({ty}, {types[ty]})')
def P(s,*a): return os.path.join(R,'out',s,*a)
def parse(s):
    for ln in open(f'{R}/videos/{s}/script.txt',encoding='utf8'):
        ln=ln.strip()
        if not ln or ln[0]=='#': continue
        sc,gap,tx=[x.strip() for x in ln.split('|',2)]; toks=[]
        for m in re.finditer(r'(\S*)\{([^=}]*)=([^}]*)\}(\S*)|(\S+)',tx):
            toks.append((m[5],m[5]) if m[5] else (m[1]+m[2]+m[4],m[1]+m[3]+m[4]))
        yield sc,float(gap),toks
def voice(s):
    import soundfile as sf
    from kokoro_onnx import Kokoro
    vz=f'{C}/voices.npz'
    if not os.path.exists(vz): np.savez(vz,**{n:np.fromfile(f'{C}/pk/voices/package/voices/{n}.bin',dtype=np.float32).reshape(-1,1,256) for n in('af_heart','am_michael','af_bella')})
    k=Kokoro(f'{C}/kokoro.onnx',vz); ph=lambda w:k.tokenizer.phonemize(w,'en-us').replace(' ','')
    t=.25;au=[np.zeros(int(t*SR),np.float32)];W=[];G=[]
    for sc,gap,toks in parse(s):
        a,_=k.create(' '.join(x[1] for x in toks),voice=VOICE,speed=SPEED,lang='en-us');a=np.asarray(a,np.float32).ravel()
        i=np.where(np.abs(a)>.006)[0];a=a[max(0,i[0]-480):i[-1]+1440]
        end=lambda w:w.rstrip('"”’\'')[-1:]
        w=np.array([max(1.5,len(ph(sp)))+(3 if end(sp) in ',:' else 5 if end(sp) in '.?!' and j<len(toks)-1 else 0) for j,(_,sp) in enumerate(toks)])
        c=np.concatenate([[0],np.cumsum(w)/w.sum()])*len(a)/SR
        W+=[dict(w=sh,t0=round(t+c[j],3),t1=round(t+c[j+1],3),seg=len(G)) for j,(sh,_) in enumerate(toks)]
        G.append(dict(scene=sc,t0=round(t,3),t1=round(t+len(a)/SR,3),text=' '.join(x[0] for x in toks)));au+=[a,np.zeros(int(gap*SR),np.float32)];t+=len(a)/SR+gap
    au=np.concatenate(au);os.makedirs(P(s),exist_ok=True);sf.write(P(s,'voice.wav'),au,SR)
    json.dump(dict(dur=len(au)/SR,words=W,segs=G),open(P(s,'timing.json'),'w'),ensure_ascii=False)
    f=lambda x:"%02d:%02d:%02d,%03d"%(x//3600,x//60%60,x%60,int(x%1*1000))
    open(P(s,s+'.srt'),'w').write('\n'.join(f"{i+1}\n{f(g['t0'])} --> {f(g['t1'])}\n{g['text']}\n" for i,g in enumerate(G)))
    print(f'{s}: {len(au)/SR:.1f}s');[print(f"  {g['t0']:6.2f} {g['scene']:8} {g['text']}") for g in G]
def preview(s,times=None):
    rules(s)
    d=json.load(open(P(s,'timing.json')))['dur'];times=times or ','.join(f'{d*(i+.5)/12:.2f}' for i in range(12));n=len(times.split(','))
    subprocess.run(['bash','-c',f'rm -f "{P(s,"still")}"/*.jpg'],check=True)
    subprocess.run(['node',R+'/render.js',s,'still',times],check=True);cols=min(6,n)
    subprocess.run(['ffmpeg','-v','error','-y','-i',P(s,'still','%02d.jpg'),'-vf',f'scale=330:-1,tile={cols}x{-(-n//cols)}:padding=8','-frames:v','1',P(s,'sheet.jpg')],check=True);print(P(s,'sheet.jpg'))
def final(s):
    rules(s)
    subprocess.run(['node',R+'/render.js',s,'frames'],check=True)
    vf='format=gbrp,scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp,format=yuv420p'
    ins=['-framerate','30','-i',P(s,'frames','%05d.jpg'),'-i',P(s,'voice.wav')];end='loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000'
    ty,types=kind(s);c=types[ty];ins+=['-i',R+('/brand/logo-animated.mp4' if c=='violet' else f'/brand/endings/{c}.mp4')]
    a='aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo'
    fl=f'[0:v]{vf},setsar=1[v0];[2:v]format=yuv420p,setsar=1[v1];[1:a]{a},apad[a0];[a0]atrim=0:{len(os.listdir(P(s,"frames")))/30:.5f}[a1];[2:a]{a},volume=-3dB[a2];[v0][a1][v1][a2]concat=n=2:v=1:a=1[v][m];[m]{end}[a]'
    how=['-filter_complex',fl,'-map','[v]','-map','[a]']
    subprocess.run(['ffmpeg','-v','error','-y',*ins,*how,'-c:v','libx264','-preset','medium','-crf','18','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-r','30','-c:a','aac','-b:a','192k','-ac','2','-movflags','+faststart',P(s,s+'.mp4')],check=True)
    subprocess.run(['rm','-rf',P(s,'frames')]);print(P(s,s+'.mp4'),os.path.getsize(P(s,s+'.mp4'))//1000,'KB')
def check(*slugs):
    from faster_whisper import WhisperModel
    m=WhisperModel(C+'/whisper',device='cpu',compute_type='int8',cpu_threads=4)
    for s in slugs:
        a=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',P(s,'voice.wav'),'-ar','16000','-ac','1','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32)
        g,_=m.transcribe(a,language='en',beam_size=5);h=' '.join(x.text.strip() for x in g)
        d=json.load(open(P(s,'timing.json')));n=lambda x:[y for y in(re.sub(r'[^a-z0-9]','',q.lower()) for q in re.sub(r'(?<=\d),\s?(?=\d{3})','',x).replace('%',' percent').split()) if y]
        A,B=n(' '.join(w['w'] for w in d['words'])),n(h);print('==',s);print('  heard:',h)
        for op,i,j,k,l in difflib.SequenceMatcher(None,A,B,autojunk=False).get_opcodes():
            if op!='equal': print('  differs: script',A[i:j],'heard',B[k:l])
if __name__=='__main__':
    c,*a=sys.argv[1:] or ['help']
    {'voice':lambda:[voice(x) for x in a],'preview':lambda:preview(*a),'final':lambda:[final(x) for x in a],'check':lambda:check(*a),'rules':lambda:[rules(x) for x in a],'lock':lock}.get(c,lambda:print(__doc__))()
