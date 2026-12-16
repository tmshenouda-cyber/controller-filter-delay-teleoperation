# Horizon sweep (wrist 1, trajectory controller, filter off): same metrics as analyze_e1b.py, by time horizon
import numpy as np, glob, os, collections, io, contextlib
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): from analyze_e1b import metrics
R=collections.defaultdict(list); P=collections.defaultdict(list)
for f in sorted(glob.glob(H+'/data_wrist_1/horizon_*_rep??.npz')):
    m,r=metrics(f); R[m['horizon']].append(r)
for h,v in sorted(R.items()):
    v=np.array(v); n=len(v); ci=stats.t.ppf(.975,n-1)*v.std(0,ddof=1)/np.sqrt(n); mu=v.mean(0)
    print(f'horizon {h} cycles ({h*10:2d} ms) n={n}  '+'  '.join(f'{s} {mu[i]:6.2f} +/- {ci[i]:.2f}' for i,s in enumerate(('delay_ms','err_mrad','rms_acc'))))
