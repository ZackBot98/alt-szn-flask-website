#!/usr/bin/env python3
"""Usage (run with .cache/venv/bin/python):
  build.py voice <slug>            script.txt -> narration, word timings, subtitles
  build.py preview <slug> [times]  contact sheet of stills (default: 12 evenly spaced)
  build.py final <slug>            render, encode, then check the result
  build.py check <slug>            transcribe narration and compare with the script

script.txt: one line per sentence:  scene | gap_seconds | text
Use {shown=spoken} when the caption should differ from the voice: {$386 million=three hundred eighty-six million dollars}"""
import sys,os,re,json,subprocess,difflib
import numpy as np
R=os.path.dirname(os.path.abspath(__file__));C=R+'/.cache';SR=24000;VOICE='af_heart';SPEED=1.07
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
    d=json.load(open(P(s,'timing.json')))['dur'];times=times or ','.join(f'{d*(i+.5)/12:.2f}' for i in range(12));n=len(times.split(','))
    subprocess.run(['bash','-c',f'rm -f "{P(s,"still")}"/*.jpg'],check=True)
    subprocess.run(['node',R+'/render.js',s,'still',times],check=True);cols=min(6,n)
    subprocess.run(['ffmpeg','-v','error','-y','-i',P(s,'still','%02d.jpg'),'-vf',f'scale=330:-1,tile={cols}x{-(-n//cols)}:padding=8','-frames:v','1',P(s,'sheet.jpg')],check=True);print(P(s,'sheet.jpg'))
def final(s):
    subprocess.run(['node',R+'/render.js',s,'frames'],check=True)
    vf='format=gbrp,scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp,format=yuv420p'
    ins=['-framerate','30','-i',P(s,'frames','%05d.jpg'),'-i',P(s,'voice.wav')];end='loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000'
    if re.search(r"look:\s*'season'",open(f'{R}/videos/{s}/scenes.js',encoding='utf8').read()):  # website look: finish on the animated logo
        a='aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo';ins+=['-i',R+'/brand/logo-animated.mp4']
        fl=f'[0:v]{vf},setsar=1[v0];[2:v]format=yuv420p,setsar=1[v1];[1:a]{a},apad[a0];[a0]atrim=0:{len(os.listdir(P(s,"frames")))/30:.5f}[a1];[2:a]{a},volume=-3dB[a2];[v0][a1][v1][a2]concat=n=2:v=1:a=1[v][m];[m]{end}[a]'
        how=['-filter_complex',fl,'-map','[v]','-map','[a]']
    else: how=['-af',end,'-vf',vf,'-shortest']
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
    {'voice':lambda:[voice(x) for x in a],'preview':lambda:preview(*a),'final':lambda:[final(x) for x in a],'check':lambda:check(*a)}.get(c,lambda:print(__doc__))()
