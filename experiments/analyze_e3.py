# E3: mean and 95% CI per condition. Delay is leader-driven raw target vs. measured tool position.
import numpy as np, glob, json, os, sys, collections
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,H+'/../src/so101_ur5e_teleop')
from so101_ur5e_teleop.config.IK import ur5e_fk
from so101_ur5e_teleop.config.FK import SO101LeaderFK
fk=SO101LeaderFK(); pattern=sys.argv[1] if len(sys.argv)>1 else 'e3_*_rep??.npz'
R=collections.defaultdict(list)
for f in sorted(glob.glob(H+'/data_e3/'+pattern)):
    d=np.load(f); m=json.loads(str(d['meta'])); js=d['joint_states']; c=d['commands']; p=m['params']
    t=c[:,0]; g=np.arange(t[0],t[-1],0.002)
    # raw (unfiltered) tool target: scaled leader displacement, same mapping as the bridge (x, y reversed)
    L=np.array([fk.fk(q)[:3,3] for q in c[:,2:7]]); raw=(L-L[0])*[-1,-1,1]*p['scale']
    tool=np.array([ur5e_fk(q)[:3,3] for q in js[:,2:8]]); tool-=ur5e_fk(m['pose'])[:3,3]
    U=np.array([np.interp(g,t,raw[:,i]) for i in range(3)]).T
    Y=np.array([np.interp(g,js[:,1],tool[:,i]) for i in range(3)]).T
    a=U-U.mean(0); b=Y-Y.mean(0)
    cc=np.array([np.sum(a[:len(a)-l]*b[l:])/(len(a)-l) for l in range(501)]); k=int(np.argmax(cc))
    lag=(k+(0.5*(cc[k-1]-cc[k+1])/(cc[k-1]-2*cc[k]+cc[k+1]) if 0<k<500 else 0))*2
    err=np.linalg.norm(c[:,13:16]-c[:,16:19],axis=1)      # filtered target vs tool, as the bridge sees it
    qd=np.array([np.interp(g,js[:,1],js[:,8+i]) for i in range(6)]).T
    acc=np.sqrt(np.mean(np.sum(np.gradient(qd,0.002,axis=0)**2,axis=1)))
    R[m['name'].rsplit('_rep',1)[0].split('_',1)[1]].append(
        (lag,1000*np.sqrt(np.mean(err**2)),1000*np.sqrt(np.mean(np.sum((U-Y)**2,axis=1))),acc,
         100*np.mean(c[:,23]>0),100*np.mean(c[:,24]>0),c[:,19].max()))
print('condition  n   delay_ms      err_mm (bridge)  err_mm (raw input)  rms_acc      vclamp%  slew%  max_cond')
for k,v in sorted(R.items()):
    v=np.array(v); n=len(v); mu=v.mean(0)
    ci=stats.t.ppf(.975,n-1)*v.std(0,ddof=1)/np.sqrt(n) if n>1 else np.full(7,np.nan)
    print(f'{k:10s}{n:2d} {mu[0]:7.1f}+-{ci[0]:4.1f}  {mu[1]:7.2f}+-{ci[1]:5.2f}   {mu[2]:7.2f}+-{ci[2]:5.2f}    {mu[3]:5.2f}+-{ci[3]:4.2f}  {mu[4]:6.1f} {mu[5]:6.1f} {mu[6]:7.1f}')
