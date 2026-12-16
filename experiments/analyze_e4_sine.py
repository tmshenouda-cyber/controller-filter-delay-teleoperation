# Hand-driven sinusoid runs (e4_envelope.py --sine): delay at the drive frequency from the phase between leader tip and actual tool.
import numpy as np, glob, os, json, sys, collections
from scipy import signal, stats
H=os.path.dirname(os.path.abspath(__file__)); SKIP=6.0   # s dropped at start (settling)
def demod(x,t,f):                      # complex amplitude of x at f (least squares sinusoid fit)
    A=np.c_[np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t),np.ones_like(t)]; a,b,_=np.linalg.lstsq(A,x,rcond=None)[0]; return a-1j*b
def analyse(path):
    d=np.load(path); c=d['commands']; js=d['joint_states']; m=json.loads(str(d['meta']))
    t=c[:,0]-c[0,0]; k=t>=SKIP; t=t[k]; c=c[k]; dt=np.median(np.diff(t))
    tip=c[:,25:28]*100; T=c[:,13:16]*100; A=c[:,16:19]*100          # cm
    uL=np.linalg.svd(tip-tip.mean(0),full_matrices=False)[2][0]; x=tip@uL
    u=np.linalg.svd(A-A.mean(0),full_matrices=False)[2][0]; u*=np.sign(np.dot(u,uL)) if False else 1
    y=A@u; z=T@u
    fr=np.fft.rfftfreq(len(x),dt)
    gf=np.arange(0.1,3.0,0.002)                                   # fine search: frequency with the most leader power
    pw=[abs(demod(x,t,g)) for g in gf]; f=gf[int(np.argmax(pw))]
    f=min(gf,key=lambda g:abs(g-f))
    X,Y,Z=demod(x,t,f),demod(y,t,f),demod(z,t,f)
    if (X*np.conj(Y)).real<0: Y,Z=-Y,-Z                              # axis sign is arbitrary: take the in-phase orientation
    ph=lambda a,b: ((np.angle(a)-np.angle(b))%(2*np.pi)) # b lags a if ph in (0,pi) with sign convention below
    # fit uses a-1j*b so phase = -phi; a lag of the output relative to input is angle(X)-angle(Y) (mod 2pi), shown as positive
    def delay(a,b):
        p=(np.angle(a)-np.angle(b)); p=(p+np.pi)%(2*np.pi)-np.pi   # delay <= half period assumed for rad
        return p/(2*np.pi*f)*1000
    nper=int(8/dt); fc,cxy=signal.coherence(x,y,1/dt,nperseg=min(len(x),nper)); coh=cxy[np.argmin(abs(fc-f))]
    gv=np.gradient(np.array([np.interp(np.arange(js[0,1]+SKIP,js[-1,1],0.002),js[:,1],js[:,8+j]) for j in range(6)]),0.002,axis=1)
    return dict(f_cmd=m.get('freq'),axis=m.get('axis'),f=f,amp=abs(X),gain=abs(Y)/abs(X),delay_e2e=delay(X,Y),delay_trk=delay(Z,Y),
                coh=coh,err=np.sqrt(np.mean(np.linalg.norm(T-A,axis=1)**2))*10,acc=np.sqrt(np.mean(gv**2)),dur=t[-1],cmax=c[:,19].max())
if __name__=='__main__':
    R=collections.defaultdict(list)
    D=sys.argv[1] if len(sys.argv)>1 else 'data_e4_sine'
    for p in sorted(q for q in glob.glob(os.path.join(H,D,'e4_sine_*.npz')) if 'ABORTED' not in q):
        r=analyse(p); R[(r['axis'],r['f_cmd'])].append(r)
        print(f"{os.path.basename(p)[:44]:44s} f={r['f']:.2f} amp={r['amp']:.1f}cm gain={r['gain']:.2f} e2e={r['delay_e2e']:6.0f}ms trk={r['delay_trk']:5.0f}ms coh={r['coh']:.2f} err={r['err']:.1f}mm acc={r['acc']:.1f}")
    print('\nper (axis, commanded Hz): mean delay end-to-end [95% CI over runs], tracking delay, error')
    for k,v in sorted(R.items()):
        e=np.array([r['delay_e2e'] for r in v]); n=len(e); h=stats.t.ppf(.975,n-1)*e.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
        print(f"{k}: n={n} e2e {e.mean():.0f} +/-{h:.0f} ms   tracking {np.mean([r['delay_trk'] for r in v]):.0f} ms   err {np.mean([r['err'] for r in v]):.1f} mm   amp {np.mean([r['amp'] for r in v]):.1f} cm")
    print('\nCompare: E3 baseline (scripted leader, same bridge tick) 166 ms; E1 filter alone 185 ms (1.5 Hz filter).')
