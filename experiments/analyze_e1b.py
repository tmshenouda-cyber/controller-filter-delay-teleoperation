# Command-rate sweep (wrist 1 only, 20-500 Hz, one session): same metrics as analyze_e1.py
import numpy as np, glob, json, os, collections
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); J=3
def metrics(f):
    d=np.load(f); m=json.loads(str(d['meta'])); js=d['joint_states']; c=d['commands']
    cj=c[c[:,2]==J]; tc=cj[:,0]; g=np.arange(tc[0],tc[-1],0.002)
    y=np.interp(g,js[:,1],js[:,2+J]-m['pose'][J]); v=np.interp(g,js[:,1],js[:,8+J]); u=np.interp(g,tc,cj[:,3+J])
    a=u-u.mean(); b=y-y.mean()
    cc=np.array([np.dot(a[:len(a)-l],b[l:])/(len(a)-l) for l in range(201)]); k=int(np.argmax(cc))
    d0=0.5*(cc[k-1]-cc[k+1])/(cc[k-1]-2*cc[k]+cc[k+1]) if 0<k<200 else 0.0
    return m, ((k+d0)*2, np.sqrt(np.mean((y[k:]-u[:len(u)-k])**2))*1000, np.sqrt(np.mean(np.gradient(v,0.002)**2)))
def report(label,files):
    R=collections.defaultdict(list)
    for f in files:
        m,r=metrics(f); R[m['rate']].append(r)
    print('==',label)
    for rate,v in sorted(R.items()):
        v=np.array(v); n=len(v); h=stats.t.ppf(.975,n-1)*v.std(0,ddof=1)/np.sqrt(n); mu=v.mean(0)
        print(f'{rate:5.0f} Hz n={n}  '+'  '.join(f'{s} {mu[i]:6.2f} +/- {h[i]:.2f}' for i,s in enumerate(('delay_ms','err_mrad','rms_acc'))))
report('Command-rate sweep, wrist 1', sorted(glob.glob(H+'/data_wrist_1/e1d_*_rep??.npz')))
report('E1 wrist 1, traj, filter off (main benchmark)', sorted(glob.glob(H+'/data/e1_traj_filt0_*_rep??.npz')))
