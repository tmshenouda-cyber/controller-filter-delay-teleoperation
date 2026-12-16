# E2 (wrist 1): measured delay vs 2*zeta/wn
import numpy as np, glob, json, os, collections
H=os.path.dirname(os.path.abspath(__file__)); J=3
R=collections.defaultdict(list)
for f in sorted(glob.glob(H+'/data_wrist_1/e2*_*_rep??.npz')):
    d=np.load(f); m=json.loads(str(d['meta'])); js=d['joint_states']; c=d['commands']
    cj=c[c[:,2]==J]; tc=cj[:,0]; g=np.arange(tc[0],tc[-1],0.002)
    u=np.interp(g,tc,cj[:,3+J])
    def lag(y):
        a=u-u.mean(); b=y-y.mean()
        cc=np.array([np.dot(a[:len(a)-l],b[l:])/(len(a)-l) for l in range(301)]); k=int(np.argmax(cc))
        return (k+(0.5*(cc[k-1]-cc[k+1])/(cc[k-1]-2*cc[k]+cc[k+1]) if 0<k<300 else 0))*2
    y=np.interp(g,js[:,1],js[:,2+J]-m['pose'][J])
    R[(m['kp'],m['f1'],m['amp'],m['fn'],m['zeta'])].append((lag(y),lag(np.interp(g,tc,cj[:,9+J]))))
print(sum(map(len,R.values())),'runs;',len(R),'of 27 settings')
print(' kp  f1  amp  fn zeta  n  total_ms  filter_ms  2z/wn_ms')
for k,v in sorted(R.items()):
    v=np.array(v); print('%3g %3g %4g %3g %4g %2d %9.1f %10.1f %9.1f'%(*k,len(v),*v.mean(0),2*k[4]/(2*np.pi*k[3])*1000))
