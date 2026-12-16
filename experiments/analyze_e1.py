import numpy as np, glob, json, os, collections
R=collections.defaultdict(list); T=[]
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','e1_*_rep??.npz'))):
    d=np.load(f); m=json.loads(str(d['meta'])); js=d['joint_states']; c=d['commands']
    res=[]
    for j in (0,2,3,4,5):
        cj=c[c[:,2]==j]; tc=cj[:,0]; g=np.arange(tc[0],tc[-1],0.002)
        y=np.interp(g,js[:,1],js[:,2+j]-m['pose'][j]); v=np.interp(g,js[:,1],js[:,8+j]); u=np.interp(g,tc,cj[:,3+j])
        a=u-u.mean(); b=y-y.mean(); L=np.arange(0,201)
        cc=np.array([np.dot(a[:len(a)-l],b[l:])/(len(a)-l) for l in L]); k=int(np.argmax(cc))
        d0=0.0
        if 0<k<len(cc)-1: d0=0.5*(cc[k-1]-cc[k+1])/(cc[k-1]-2*cc[k]+cc[k+1])
        res.append(((L[k]+d0)*2, np.sqrt(np.mean((y[k:]-u[:len(u)-k])**2))*1000, np.sqrt(np.mean(np.gradient(v,0.002)**2))))
    R[(m['controller'],int(m['filter']))].append(np.mean(res,0))
    p=np.diff(c[:,0])*1000; T.append((p.max(),(p>15).sum()))
for k,v in sorted(R.items()):
    v=np.array(v); n=len(v)
    s=v.std(0,ddof=1) if n>1 else v[0]*np.nan
    print(k,'n=%d'%n,'lag %.1f±%.1f ms'%(v[:,0].mean(),s[0]),'err %.2f±%.2f mrad'%(v[:,1].mean(),s[1]),'acc %.2f±%.2f'%(v[:,2].mean(),s[2]))
print('worst loop max %.1f ms; cycles>15ms total %d'%(max(t[0] for t in T), sum(t[1] for t in T)))

# --- 95% t-intervals, paired by repeat, and controller x filter interaction
from scipy import stats
names=['delay_ms','error_mrad','rms_accel']
X={k:np.array(v) for k,v in R.items()}   # files are sorted, so rows are rep 1..5
def ci(x):
    x=np.asarray(x); h=stats.t.ppf(0.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); return f'{x.mean():8.2f} [{x.mean()-h:8.2f}, {x.mean()+h:8.2f}]'
for i,n in enumerate(names):
    print('\n==',n)
    for k in sorted(X): print('  %-12s'%f'{k[0]} f{k[1]}', ci(X[k][:,i]))
    for c in ('traj','fpos','fvel'): print('  filter effect', c, ci(X[(c,1)][:,i]-X[(c,0)][:,i]))
    for a,b in (('fvel','fpos'),('fvel','traj'),('fpos','traj')):
        for fl in (0,1): print(f'  {a}-{b} f{fl}   ', ci(X[(a,fl)][:,i]-X[(b,fl)][:,i]))
    Y=np.stack([[X[(c,f)][:,i] for f in (0,1)] for c in ('traj','fpos','fvel')])  # C x F x reps
    C,F,N=Y.shape; g=Y.mean()
    sub=Y.mean((0,1))
    def rm(eff,err_cells,df1):
        df2=df1*(N-1); Fv=(eff/df1)/(err_cells/df2); return f'F({df1},{df2})={Fv:.0f} p={stats.f.sf(Fv,df1,df2):.1e} partial eta2={eff/(eff+err_cells):.3f}'
    mc=Y.mean((1,2)); mf=Y.mean((0,2)); mcf=Y.mean(2)
    ssC=F*N*((mc-g)**2).sum(); ssF=C*N*((mf-g)**2).sum()
    ssCF=N*((mcf-mc[:,None]-mf[None,:]+g)**2).sum()
    eC=F*((Y.mean(1)-mc[:,None]-sub[None,:]+g)**2).sum()
    eF=C*((Y.mean(0)-mf[:,None]-sub[None,:]+g)**2).sum()
    res=Y-mcf[:,:,None]-Y.mean(1)[:,None,:]-Y.mean(0)[None,:,:]+mc[:,None,None]+mf[None,:,None]+sub[None,None,:]-g
    eCF=(res**2).sum()
    print('  ANOVA controller :',rm(ssC,eC,C-1))
    print('  ANOVA filter     :',rm(ssF,eF,F-1))
    print('  ANOVA interaction:',rm(ssCF,eCF,(C-1)*(F-1)))
