"""Every sound here is made from sine waves and noise in this file: no samples, no borrowed music."""
import numpy as np
SR=48000
def tt(d): return np.arange(int(d*SR))/SR
def env(t,a,d): return np.minimum(1,t/a)*np.exp(-t/d)
def noise(n,seed=1): return np.random.default_rng(seed).standard_normal(n)
def band(x,lo,hi):
    f=np.fft.rfft(x);w=np.fft.rfftfreq(len(x),1/SR);f*=1/(1+(lo/np.maximum(w,1))**4)*1/(1+(w/hi)**4);return np.fft.irfft(f,len(x))
def sweep(t,f0,f1,k): f=f1+(f0-f1)*np.exp(-t/k);return np.sin(2*np.pi*np.cumsum(f)/SR)
def pop(): t=tt(.12);return sweep(t,260,980,.03)*env(t,.003,.03)*.9
def ding(): t=tt(1.1);return sum(a*np.sin(2*np.pi*f*t)*np.exp(-t/d) for f,a,d in((1318.5,.5,.35),(2637,.22,.2),(3951,.08,.1)))*np.minimum(1,t/.002)
def knock(s=1): t=tt(.35);return (np.sin(2*np.pi*310*s*t)*np.exp(-t/.045)+.6*np.sin(2*np.pi*742*s*t)*np.exp(-t/.026)+.35*np.sin(2*np.pi*1290*s*t)*np.exp(-t/.014)+.5*band(noise(len(t)),900,5000)*np.exp(-t/.006))*.8
def gavel(): a=knock();b=np.zeros(len(a)+int(.04*SR));b[:len(a)]+=a;b[-len(a):]+=.25*knock(1.12);return b
def whoosh(): t=tt(.36);n=noise(len(t),3);p=t/.36;return (band(n,300,1400)*(1-p)+band(n,900,4200)*p)*np.sin(np.pi*p)**2*.9
def hiss(): t=tt(.8);return band(noise(len(t),5),2500,9000)*np.minimum(1,t/.05)*np.exp(-t/.25)*.5
def boing(): t=tt(.6);return np.sin(2*np.pi*np.cumsum(230+150*np.exp(-t/.25)*np.sin(2*np.pi*11*t)+120*t)/SR)*env(t,.004,.2)*.7
def munch():
    o=np.zeros(int(.75*SR))
    for i,s in enumerate((0,.2,.42)): t=tt(.13);x=band(noise(len(t),20+i),250,2600)*env(t,.01,.035)*1.1;k=int(s*SR);o[k:k+len(x)]+=x
    return o
def snore(): t=tt(1.3);p=np.clip(t/1.3,0,1);return band(noise(len(t),8),90,520)*(.55+.45*np.sign(np.sin(2*np.pi*27*t)))*np.sin(np.pi*p)**1.5*1.3
def snip():
    o=np.zeros(int(.34*SR))
    for s in (0,.17): t=tt(.08);x=(band(noise(len(t),31),3000,11000)*.8+.3*np.sin(2*np.pi*4200*t))*env(t,.002,.016);k=int(s*SR);o[k:k+len(x)]+=x
    return o
def ripple():
    o=np.zeros(int(1.75*SR));t=tt(.09)
    for i in range(24): f=420*2**((i%12)/12+i//12*.5);x=sweep(t,f*.7,f*1.25,.02)*env(t,.002,.022)*.45;k=int(i*.066*SR);o[k:k+len(x)]+=x
    return o
def tada():
    o=np.zeros(int(1.5*SR))
    for i,f in enumerate((523.25,659.25,783.99,1046.5)): x=mallet(f,1.1)*.55;k=int(i*.075*SR);o[k:k+len(x)]+=x
    return o
def dun():
    o=np.zeros(int(1.3*SR))
    for s,f in ((0,98),(.26,73.4)): t=tt(1.0);x=(np.sin(2*np.pi*f*t)+.5*np.sin(4*np.pi*f*t)+.25*np.sin(6*np.pi*f*t))*env(t,.006,.26)*.8;k=int(s*SR);o[k:k+len(x)]+=x
    return o
def shimmer():
    o=np.zeros(int(1.2*SR))
    for i,f in enumerate((1568,1318.5,1174.7,1046.5,880,784)): x=mallet(f,.6)*.28;k=int(i*.06*SR);o[k:k+len(x)]+=x
    return o
def bell():
    o=np.zeros(int(1.8*SR))
    for s_,f in ((0,784),(.42,622.25)): t=tt(1.3);x=sum(a*np.sin(2*np.pi*f*m*t)*np.exp(-t/d) for m,a,d in((1,.6,.4),(2.76,.18,.16),(5.4,.06,.07)))*np.minimum(1,t/.003);k=int(s_*SR);o[k:k+len(x)]+=x
    return o
def buzz():
    o=np.zeros(int(.8*SR))
    for s_ in (0,.36): t=tt(.26);x=np.tanh(3*np.sin(2*np.pi*165*t))*np.sin(np.pi*np.clip(t/.26,0,1))**.5*.35;k=int(s_*SR);o[k:k+len(x)]+=x
    return o
def drip(): t=tt(.14);return sweep(t,620,1750,.05)*env(t,.002,.03)*.6
def jingle():
    o=np.zeros(int(1.3*SR))
    for i,at in enumerate((0,.16,.32,.48,.64)): t=tt(.5);x=sum(np.sin(2*np.pi*f*t)*np.exp(-t/.09) for f in(4186,5274,6272,7040))*.09*(1 if i%2==0 else .6);k=int(at*SR);o[k:k+len(x)]+=x
    return o
def choir():
    t=tt(2.6);o=np.zeros(len(t))
    for f in(261.6,329.6,392,523.3): 
        for d in(-.004,0,.005): o+=np.sin(2*np.pi*f*(1+d)*t+2.2*np.sin(2*np.pi*5*t))*.05+np.sin(4*np.pi*f*(1+d)*t)*.02
    return o*np.minimum(1,t/.35)*np.minimum(1,(2.6-t)/.9)
def womp():
    o=np.zeros(int(1.5*SR))
    for i,(f,d) in enumerate(((233,.32),(207.7,.32),(185,.75))): t=tt(d);x=np.tanh(1.6*sum(np.sin(2*np.pi*f*h*t+(.25*np.sin(2*np.pi*6*t) if i==2 else 0))/h for h in(1,2,3,4)))*np.minimum(1,t/.03)*np.minimum(1,(d-t)/.12)*.3;k=int(i*.34*SR);o[k:k+len(x)]+=x
    return o
def scratch():
    t=tt(.42);p=t/.42;n=band(noise(len(t),77),500,5200);return n*np.abs(np.sin(np.pi*(p*2.2)**1.4))*(1-p)**.4*1.0
def bleep(): t=tt(1.05);return np.sin(2*np.pi*1000*t)*np.minimum(1,t/.004)*np.minimum(1,(1.05-t)/.004)*.42
def spooky():
    o=np.zeros(int(2.2*SR))
    for i,f in enumerate((440,415.3,440,349.2,311.1)): x=mallet(f,.9)*.4;k=int(i*.21*SR);o[k:k+len(x)]+=x
    return o
def brr():
    t=tt(1.2);return band(noise(len(t),91),350,1500)*np.sin(np.pi*t/1.2)**1.2*(.6+.4*np.sin(2*np.pi*.9*t))*.8
def shutter():
    o=np.zeros(int(.3*SR))
    for s,a in ((0,1),(.09,.8)): t=tt(.07);x=band(noise(len(t),41),1200,8000)*env(t,.001,.012)*1.4*a;k=int(s*SR);o[k:k+len(x)]+=x
    return o
def mallet(f,d=.5): t=tt(d);return (np.sin(2*np.pi*f*t)*np.exp(-t/(.22*(440/f)**.35))+.28*np.sin(2*np.pi*f*4*t)*np.exp(-t/.045))*np.minimum(1,t/.002)
def tune(dur,bpm=112):
    """a light tiptoe for toy marimba: bass on the beat, chords off it, a small melody on top"""
    b=60/bpm;o=np.zeros(int((dur+2)*SR));hz=lambda m:440*2**((m-69)/12)
    def put(at,m,v,d=.5):
        x=mallet(hz(m),d)*v;k=int(at*SR);e=min(len(o),k+len(x))
        if k<len(o): o[k:e]+=x[:e-k]
    chords=[(48,(64,67,72)),(45,(64,69,72)),(53,(65,69,72)),(55,(65,67,71))]*2;mel=[[76,None,79,None,76,None,72,None],[None,72,None,74,76,None,None,None],[77,None,76,None,74,None,72,None],[None,71,None,72,74,None,None,None],[76,None,79,None,84,None,79,None],[None,81,None,79,76,None,None,None],[77,None,76,None,74,None,77,None],[None,74,None,71,72,None,None,None]]
    n=0
    while n*4*b<dur:
        r,c=chords[n%8];t0=n*4*b
        for q,m in((0,r),(2,r+7)): put(t0+q*b,m,.5,.6)
        for q in(1,3): [put(t0+q*b,m,.16,.3) for m in c]
        for i,m in enumerate(mel[n%8]):
            if m: put(t0+i*b/2,m,.24,.45)
        n+=1
    return o[:int(dur*SR)]
