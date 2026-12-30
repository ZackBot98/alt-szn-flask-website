#!/usr/bin/env python3
"""Usage (run with .cache/venv/bin/python):
  build.py voice <slug>            script.txt -> each character's voice, word timings, mouth shapes, sound mix
  build.py check <slug>            listen to the voices with a speech recognizer and compare with the script
  build.py preview <slug> [times]  contact sheet of stills (default: one per line of the script)
  build.py draw <slug>             draw every frame (slow, safe to stop and run again: it carries on where it stopped)
  build.py final <slug>            draw what is missing, add captions and sound, encode, then check the finished file"""
import sys,os,re,json,subprocess,difflib
import numpy as np
R=os.path.dirname(os.path.abspath(__file__));C=R+'/.cache';SR=24000
CAST=json.load(open(R+'/cast.json'))
def P(s,*a): return os.path.join(R,'out',s,*a)
def parse(s):
    for ln in open(f'{R}/stories/{s}/script.txt',encoding='utf8'):
        ln=ln.strip()
        if not ln or ln[0]=='#': continue
        sc,who,gap,tx=[x.strip() for x in ln.split('|',3)]; toks=[]
        for m in re.finditer(r'(\S*)\{([^=}]*)=([^}]*)\}(\S*)|(\S+)',tx): toks.append((m[5],m[5]) if m[5] else (m[1]+m[2]+m[4],m[1]+m[3]+m[4]))
        yield sc,who,float(gap),toks
clean=lambda x:re.sub(r'[^a-z0-9]','',x.lower())
# phoneme -> [open, wide, round, closed]; what the mouth does for each sound
VIS={**dict.fromkeys('ɑaæʌɐ',(1,.75,0)),**dict.fromkeys('ɛeA',(.7,.9,0)),**dict.fromkeys('ɔOW',(.8,.3,.8)),**dict.fromkeys('oʊuUwQ',(.45,.15,1)),**dict.fromkeys('iIɪY',(.42,1,0)),**dict.fromkeys('əɜᵊɚ',(.5,.6,.1)),**dict.fromkeys('mbp',(0,.5,.1)),**dict.fromkeys('fv',(.14,.6,0)),**dict.fromkeys('szʃʒʧʤT',(.24,.75,.1)),**dict.fromkeys('tdnlkɡgŋhj',(.32,.65,0)),**dict.fromkeys('ɹr',(.34,.35,.6)),**dict.fromkeys('θð',(.3,.7,0))}
def load(): 
    from kokoro_onnx import Kokoro
    vz=f'{C}/voices.npz';need=sorted({c['voice'] for c in CAST.values()})
    np.savez(vz,**{n:np.fromfile(f'{C}/pk/voices/package/voices/{n}.bin',dtype=np.float32).reshape(-1,1,256) for n in need})
    return Kokoro(f'{C}/kokoro.onnx',vz)
def whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(C+'/whisper',device='cpu',compute_type='int8',cpu_threads=4)
def voice(s):
    import soundfile as sf
    k=load();lang=lambda v:'en-gb' if v[0]=='b' else 'en-us';W=[];G=[];t=.12;au=[np.zeros(int(t*SR),np.float32)];os.makedirs(P(s),exist_ok=True);wm=whisper()
    for sc,who,gap,toks in parse(s):
        c=CAST[who];v=c['voice'];ph=lambda w:re.sub(r'[ˈˌː ,.?!]','',k.tokenizer.phonemize(w,lang(v)))
        a,_=k.create(' '.join(x[1] for x in toks),voice=v,speed=c['speed'],lang=lang(v));a=np.asarray(a,np.float32).ravel()
        i=np.where(np.abs(a)>.006)[0];a=a[max(0,i[0]-360):i[-1]+1200];r=np.sqrt(np.mean(a[np.abs(a)>.01]**2));a=a*(.1/r);a=np.tanh(a*1.05)/1.05
        # first guess from phoneme lengths, then snap to where the recognizer hears each word
        n=np.array([max(1.5,len(ph(sp)))+(3 if sp[-1] in ',:' else 6 if sp[-1] in '.?!' and j<len(toks)-1 else 0) for j,(_,sp) in enumerate(toks)]);cu=np.concatenate([[0],np.cumsum(n)/n.sum()])*len(a)/SR;t0=list(cu[:-1]);t1=list(cu[1:])
        a16=np.interp(np.arange(0,len(a),1.5),np.arange(len(a)),a).astype(np.float32);seg,_i=wm.transcribe(np.concatenate([np.zeros(1600,np.float32),a16,np.zeros(4800,np.float32)]),language='en',beam_size=5,word_timestamps=True);H=[w for g in seg for w in g.words]
        for op,i0,i1,j0,j1 in difflib.SequenceMatcher(None,[clean(x[1]) for x in toks],[clean(h.word) for h in H],autojunk=False).get_opcodes():
            if op=='equal':
                for p in range(i1-i0): t0[i0+p]=max(0,H[j0+p].start-.1);t1[i0+p]=min(len(a)/SR,H[j0+p].end-.1)
        t0[0]=0
        for j in range(1,len(t0)): t0[j]=max(t0[j],t0[j-1]+.05)
        for j in range(len(t0)): t1[j]=max(t0[j]+.06,min(t1[j],t0[j+1] if j+1<len(t0) else len(a)/SR))
        for j,(sh,sp) in enumerate(toks): W.append(dict(w=sh,t0=round(t+t0[j],3),t1=round(t+t1[j],3),seg=len(G),ph=ph(sp)))
        G.append(dict(scene=sc,who=who,t0=round(t,3),t1=round(t+len(a)/SR,3),text=' '.join(x[0] for x in toks)));au+=[a,np.zeros(int(gap*SR),np.float32)];t+=len(a)/SR+gap
    au=np.concatenate(au);sf.write(P(s,'voice.wav'),au,SR);dur=len(au)/SR
    # mouth track: 30 values a second of [open, wide, round], shaped by the sound and sized by the loudness
    F=30;N=int(dur*F)+1;env=np.array([np.sqrt(np.mean(au[max(0,int((i/F-.02)*SR)):int((i/F+.045)*SR)+1]**2)) for i in range(N)]);env=np.clip(env/.13,0,1)**.7;M=np.zeros((N,3))
    for w in W:
        q=[VIS.get(x) for x in w['ph']];q=[x for x in q if x] or [(.4,.6,0)]
        for i in range(int(w['t0']*F),min(N,int(w['t1']*F)+1)):
            u=min(len(q)-1,max(0,int((i/F-w['t0'])/max(.05,w['t1']-w['t0'])*len(q))));M[i]=q[u]
    M[:,0]*=env;K=np.array([.2,.6,.2]);M=np.stack([np.convolve(M[:,j],K,'same') for j in range(3)],1)
    json.dump(dict(dur=dur,words=W,segs=G,mouth=np.round(M,3).tolist(),cast=CAST),open(P(s,'timing.json'),'w'),ensure_ascii=False)
    print(f'{s}: {dur:.1f}s, {len(W)} words');[print(f"  {g['t0']:6.2f} {g['scene']:8}{g['who']:9} {g['text']}") for g in G]
def heard(path): return ' '.join(x.text.strip() for x in whisper().transcribe(np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',path,'-ar','16000','-ac','1','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32),language='en',beam_size=5)[0])
def check(s,path=None):
    h=heard(path or P(s,'voice.wav'));d=json.load(open(P(s,'timing.json')));NUM={'20':'twenty','25':'twenty five','2':'two','3':'three','4':'four','8':'eight'};n=lambda x:[y for z in map(clean,re.sub(r'\$25','25 dollar',x).replace('-',' ').split()) if z for y in NUM.get(z,z).split()];A,B=n(' '.join(w['w'] for w in d['words'])),n(h);print('  heard:',h);bad=0
    for op,i,j,k,l in difflib.SequenceMatcher(None,A,B,autojunk=False).get_opcodes():
        if op!='equal': bad+=1;print('  differs: script',A[i:j],'heard',B[k:l])
    print('  every word heard as written' if not bad else f'  {bad} places to look at')
def when(d,scene,w):
    S=[g for g in d['segs'] if g['scene']==scene]
    if not S: sys.exit(f'sfx.txt: no scene {scene}')
    if w=='start': return S[0]['t0']
    if w=='end': return S[-1]['t1']
    a,n=(w.split('#')+['1'])[:2];q=[x for x in d['words'] if d['segs'][x['seg']]['scene']==scene and (clean(x['w'])==clean(a) or clean(a) in map(clean,x['w'].split('-')))]
    if len(q)<int(n): sys.exit(f'sfx.txt: "{w}" is not said in {scene}')
    return q[int(n)-1]['t0']
def mix(s):
    """voices + effects + a quiet tune that ducks under speech and stops where story.quiet says"""
    import soundfile as sf
    sys.path.insert(0,R+'/engine');import sound as X
    d=json.load(open(P(s,'timing.json')));v,_=sf.read(P(s,'voice.wav'));v=np.interp(np.arange(0,len(v),.5),np.arange(len(v)),v);N=len(v);fx=np.zeros(N+X.SR*2);quiet=[]
    for ln in open(f'{R}/stories/{s}/sfx.txt',encoding='utf8'):
        ln=ln.strip()
        if not ln or ln[0]=='#': continue
        n,sc,w,off,g=[x.strip() for x in ln.split('|')]
        if n=='silence': t=when(d,sc,w)+float(off);quiet.append((t,t+float(g)));continue
        x=getattr(X,n)()*float(g)*.2;k=max(0,int((when(d,sc,w)+float(off))*X.SR));e=min(len(fx),k+len(x));fx[k:e]+=x[:e-k]
    m=X.tune(N/X.SR);t=np.arange(N)/X.SR;duck=np.ones(N)
    for g in d['segs']: duck[int(max(0,g['t0']-.12)*X.SR):int((g['t1']+.12)*X.SR)]=.5
    for a,b in quiet: duck[int(a*X.SR):int(b*X.SR)]=0
    k=int(.08*X.SR);c=np.cumsum(np.concatenate([np.full(k,duck[0]),duck]));duck=((c[k:]-c[:-k])/k)[:N];m=m[:N]*duck*np.clip((t[-1]-t)/.8,0,1)*.075
    o=v+fx[:N]+m;o=np.tanh(o*1.02);sf.write(P(s,'mix.wav'),np.stack([o,o],1),X.SR);print(f'mix: voice peak {abs(v).max():.2f}, effects {abs(fx).max():.2f}, tune {abs(m).max():.3f}')
def preview(s,times=None):
    d=json.load(open(P(s,'timing.json')));times=times or ','.join(f"{(g['t0']+g['t1'])/2:.2f}" for g in d['segs']);n=len(times.split(','))
    subprocess.run(['node',R+'/render.js',s,'still',times],check=True);c=min(7,n);subprocess.run(['ffmpeg','-v','error','-y','-i',P(s,'still','%02d.jpg'),'-vf',f'scale=360:-1,tile={c}x{-(-n//c)}:padding=6','-frames:v','1',P(s,'sheet.jpg')],check=True);print(P(s,'sheet.jpg'))
def draw(s):
    while (r:=subprocess.run(['node',R+'/render.js',s,'frames']).returncode)==3: pass
    if r: sys.exit('drawing stopped with an error')
def final(s):
    draw(s);mix(s);subprocess.run(['node',R+'/compose.js',s],check=True);out=P(s,s+'.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',P(s,'parts.txt'),'-i',P(s,'mix.wav'),'-map','0:v','-map','1:a','-c:v','copy','-af','loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',out],check=True)
    print(out,os.path.getsize(out)//1000,'KB');check(s,out)
if __name__=='__main__':
    c,*a=sys.argv[1:] or ['help']
    {'voice':lambda:voice(*a),'check':lambda:check(*a),'preview':lambda:preview(*a),'draw':lambda:draw(*a),'mix':lambda:mix(*a),'final':lambda:final(*a)}.get(c,lambda:print(__doc__))()
