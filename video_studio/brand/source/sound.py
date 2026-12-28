import numpy as np, wave
sr=48000;D=3.5;n=int(sr*D);x=np.zeros(n);t=np.arange(n)/sr;rng=np.random.default_rng(4)
def add(a,s):
    i=int(a*sr);m=min(len(s),n-i);x[i:i+m]+=s[:m]
def T(d):return np.arange(int(sr*d))/sr
sin=lambda f,q:np.sin(2*np.pi*f*q)
q=T(.42);add(0,.10*np.sin(2*np.pi*np.cumsum(900-1300*q)/sr)*(q/.42)**1.5)            # cube falls
q=T(.6);add(.42,.75*np.sin(2*np.pi*np.cumsum(48+110*np.exp(-q*28))/sr)*np.exp(-q*8));add(.42,.22*rng.standard_normal(len(q))*np.exp(-q*70))
q=T(.14)
for a,f in((.95,220),(1.07,262),(1.19,330)):add(a,.34*sin(f,q)*np.exp(-q*38)+.10*rng.standard_normal(len(q))*np.exp(-q*150))  # a, l, t
q=T(.3)
for i,f in enumerate((392,494,587,784)):add(1.38+i*.08,.15*sin(f,q)*np.exp(-q*14))                                             # bars
q=T(1.5)
for a,f in((1.64,784),(1.80,1175)):add(a,.24*(sin(f,q)+.35*sin(2*f,q)*np.exp(-q*6))*np.exp(-q*3.6)*np.minimum(1,q/.004))       # signal
x*=np.minimum(1,(D-t)/.25);x*=.7/np.abs(x).max()
w=wave.open('sound.wav','wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes((x*32767).astype('<i2').tobytes());w.close()
