# All manuscript figures at FINAL printed size (column 3.45 in, double column 7.1 in) in one style, so text is the same size everywhere.
import os, re, glob, json, collections, sys
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as L
from scipy import signal, stats
H=os.path.dirname(os.path.abspath(__file__)); OUT=H+'/figs/paper_final'; os.makedirs(OUT,exist_ok=True)
COL,FULL=3.45,7.1
BLUE,ORANGE,GREEN='#0072B2','#D55E00','#009E73'   # colorblind-safe (Okabe-Ito); line style / hatch also differ, so grayscale still reads
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':7,'axes.labelsize':7.5,'axes.titlesize':7.5,
    'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,'axes.linewidth':0.6,'lines.linewidth':0.9,'lines.markersize':3.2,
    'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'axes.grid':True,'grid.color':'#b0b0b0','grid.alpha':0.3,'grid.linewidth':0.4,'axes.axisbelow':True,'savefig.dpi':300,'pdf.fonttype':42,
    'legend.frameon':False,'figure.dpi':150})
def save(fig,name):
    fig.savefig(f'{OUT}/{name}.png'); fig.savefig(f'{OUT}/{name}.pdf'); plt.close(fig)   # no bbox_inches=tight: the size stays exact
def panel(a,s): a.text(0.0,1.04,s,transform=a.transAxes,fontsize=7.5,fontweight='bold',va='bottom',ha='left')
def metrics(js,c,pose,J):   # same definitions as analyze_e1.py
    cj=c[c[:,2]==J]; tc=cj[:,0]; g=np.arange(tc[0],tc[-1],0.002)
    y=np.interp(g,js[:,1],js[:,2+J]-pose[J]); v=np.interp(g,js[:,1],js[:,8+J]); u=np.interp(g,tc,cj[:,3+J])
    a=u-u.mean(); b=y-y.mean()
    cc=np.array([np.dot(a[:len(a)-l],b[l:])/(len(a)-l) for l in range(201)]); k=int(np.argmax(cc))
    d0=0.5*(cc[k-1]-cc[k+1])/(cc[k-1]-2*cc[k]+cc[k+1]) if 0<k<200 else 0.0
    return (k+d0)*2, np.sqrt(np.mean((y[k:]-u[:len(u)-k])**2))*1000, np.sqrt(np.mean(np.gradient(v,0.002)**2))

def load(pattern,joints,key):
    R=collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(H,pattern))):
        d=np.load(f); m=json.loads(str(d['meta'])); js=d['joint_states']; c=d['commands']
        R[key(m)].append(np.mean([metrics(js,c,m['pose'],j) for j in joints],0))
    out={}
    for k,v in R.items():
        v=np.array(v); n=len(v)
        out[k]=(v.mean(0), stats.t.ppf(.975,n-1)*v.std(0,ddof=1)/np.sqrt(n))
    return out


# ---------------------------------------------------------------- Fig: E1 traces (wrist 1, filter off)
fig,ax=plt.subplots(2,3,figsize=(FULL,2.9),sharex=True,sharey='row',constrained_layout=True)
for k,(ctl,title) in enumerate((('traj','Trajectory controller'),('fpos','Forward position'),('fvel','Forward velocity'))):
    f,=glob.glob(f'{H}/data/e1_{ctl}_filt0_*_rep01.npz'); d=np.load(f); js=d['joint_states']; c=d['commands']; pose=json.loads(str(d['meta']))['pose']
    cj=c[c[:,2]==3]; tc=cj[:,0]; g=np.arange(tc[0],tc[-1],0.002); t=g-tc[0]-2.0
    ax[0,k].plot(t,np.interp(g,js[:,1],js[:,11]),color='black',lw=.4)
    ax[1,k].plot(t,(np.interp(g,js[:,1],js[:,5]-pose[3])-np.interp(g,tc,cj[:,6]))*1000,color='black',lw=.5)
    ax[0,k].set_title(title); ax[1,k].set_xlabel('Time [s]'); ax[0,k].set_xlim(0,30); panel(ax[0,k],'(%s)'%'abc'[k])
ax[0,0].set_ylabel('Velocity [rad/s]'); ax[1,0].set_ylabel('Tracking error [mrad]')
save(fig,'e1_traces')
# ---------------------------------------------------------------- Fig: E1 summary (delay, RMSE, acceleration)
e1=load('data/e1_*_rep??.npz',(0,2,3,4,5),lambda m:(m['controller'],bool(m['filter'])))
C=('traj','fpos','fvel'); x=np.arange(3)
fig,ax=plt.subplots(1,3,figsize=(FULL,2.2),constrained_layout=True)
for i,(a,yl) in enumerate(zip(ax,('Delay [ms]','RMSE [mrad]','RMS angular acceleration [rad/s$^2$]'))):
    for on,off,kw,lab in ((False,-.18,dict(facecolor='#CFE3F3',edgecolor=BLUE,hatch='////',linewidth=.7),'Prefilter off'),(True,.18,dict(facecolor=ORANGE,edgecolor='#8A3A00',linewidth=.7),'Prefilter on')):
        a.bar(x+off,[e1[(c,on)][0][i] for c in C],.36,yerr=[e1[(c,on)][1][i] for c in C],capsize=2.5,ecolor='black',error_kw=dict(lw=.9,capthick=.9),label=lab,**kw)
    a.set_xticks(x,['Trajectory','Forward\nposition','Forward\nvelocity']); a.set_ylabel(yl); panel(a,'(%s)'%'abc'[i])
ax[2].legend(loc='upper right'); save(fig,'e1_summary')
# ---------------------------------------------------------------- Fig: PSD (filter off)
FS=500.0; NPS=2048; P=collections.defaultdict(list)
for f in sorted(glob.glob(H+'/data/e1_*_filt0_*_rep??.npz')):
    d=np.load(f); m=json.loads(str(d['meta'])); js=d['joint_states']; c=d['commands']
    for j in sorted(set(c[:,2].astype(int))):
        tc=c[c[:,2]==j][:,0]; g=np.arange(tc[0],tc[-1],1/FS); qd=np.interp(g,js[:,1],js[:,8+j])
        fr,p=signal.welch(qd-qd.mean(),FS,window='hann',nperseg=NPS,noverlap=NPS//2,detrend=False); P[(m['controller'],j)].append(p)
JN={2:'Elbow',1:'Shoulder lift',0:'Shoulder pan',3:'Wrist 1',4:'Wrist 2',5:'Wrist 3'}; ORDER=[2,1,0,3,4,5]
STY={'traj':('-',.9,'Trajectory',ORANGE),'fpos':('-',.9,'Forward position',BLUE),'fvel':('-',.9,'Forward velocity',GREEN)}
fig,ax=plt.subplots(3,2,figsize=(FULL,5.6),constrained_layout=True)
for k,(a,j) in enumerate(zip(ax.flat,ORDER)):
    for ctl in ('traj','fpos','fvel'):
        ls,lw,lab,col=STY[ctl]; a.semilogy(fr,np.mean(P[(ctl,j)],0),color=col,ls=ls,lw=lw,label=lab)
    a.set_xlim(0,125); a.set_title(JN[j]); a.set_xlabel('Frequency [Hz]'); a.set_ylabel('PSD [rad$^2$/s$^2$/Hz]')
h,l=ax[0,0].get_legend_handles_labels(); fig.get_layout_engine().set(rect=(0,.05,1,.95)); fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.5,0)); save(fig,'e1_psd')
# ---------------------------------------------------------------- Fig: command rate (20-500 Hz, one session)
eb=load('data_wrist_1/e1d_*_rep??.npz',(3,),lambda m:m['rate']); r=sorted(eb)
fig=plt.figure(figsize=(COL,4.6),constrained_layout=True)
gs=fig.add_gridspec(4,1,height_ratios=[1,1,1,1.25])
ax=[fig.add_subplot(gs[0])]; ax+= [fig.add_subplot(gs[i],sharex=ax[0]) for i in (1,2)]
for i,(a,l) in enumerate(zip(ax,('Delay [ms]','RMSE [mrad]','RMS accel. [rad/s$^2$]'))):
    a.errorbar(r,[eb[k][0][i] for k in r],yerr=[eb[k][1][i] for k in r],color=BLUE,marker='o',capsize=2.5,lw=1.1,elinewidth=.9,ecolor='black')
    a.set_ylabel(l); a.set_ylim(bottom=0); panel(a,'(%s)'%'abc'[i])
ax[2].set_xlabel('Command rate [Hz]'); ax[2].set_xscale('log'); ax[2].set_xticks(r); ax[2].set_xticklabels([f'{k:g}' for k in r]); ax[2].minorticks_off(); ax[2].tick_params(axis='x',labelsize=6)
for t in ax[2].get_xticklabels():
    if t.get_text()=='100': t.set_ha('center')
    if t.get_text()=='125': t.set_ha('left')
plt.setp(ax[0].get_xticklabels(),visible=False); plt.setp(ax[1].get_xticklabels(),visible=False)
for a in ax: a.yaxis.set_label_coords(-0.11,0.5)
# (d) velocity spectrum of wrist 1 at three command rates, mean of the five repeats
d_=fig.add_subplot(gs[3]); ax.append(d_)
for rate,col,ls in ((20,BLUE,'-'),(80,ORANGE,'-'),(100,GREEN,'-')):
    Ps=[]
    for f in sorted(glob.glob(H+f'/data_wrist_1/e1d_*_r{rate}_rep0?.npz')):
        z=np.load(f); js=z['joint_states']; c=z['commands']; cj=c[c[:,2]==3]; tc=cj[:,0]
        g=np.arange(tc[0],tc[-1],0.002); v=np.interp(g,js[:,1],js[:,8+3])
        fr,P=signal.welch(v,500,window='hann',nperseg=2048); Ps.append(P)
    d_.semilogy(fr,np.mean(Ps,0),color=col,lw=.7,ls=ls,label=f'{rate} Hz')
d_.set_xlim(0,250); d_.set_ylim(1e-9,1e1); d_.set_xlabel('Frequency [Hz]'); d_.set_ylabel('PSD [rad$^2$/s$^2$/Hz]')
d_.legend(loc='upper right',ncol=3,title='Command rate',title_fontsize=6.5,columnspacing=1); panel(d_,'(d)')
d_.yaxis.set_label_coords(-0.11,0.5)
save(fig,'e1b_command_rate')
# ---------------------------------------------------------------- Fig: E2 filter settings
Rr=np.loadtxt(H+'/data_wrist_1/e2_stats.txt',skiprows=2); kp,f1,amp,fn,z,n,tot,fil,form=Rr.T
fig,ax=plt.subplots(2,2,figsize=(FULL,3.5),constrained_layout=True)
ST={1:(BLUE,'o'),1.5:(ORANGE,'s'),3:(GREEN,'^')}
def draw(a,mask,xv,col='black',mk='o'):
    i=np.where(mask)[0]; i=i[np.argsort(xv[i])]
    a.plot(xv[i],fil[i],'-',color=col,marker=mk); a.plot(xv[i],tot[i],':',color=col,marker=mk,mfc='white',lw=1.2); a.plot(xv[i],form[i],'--',color=col,lw=.8)
base=(kp==4)&(f1==1)&(amp==.1)
ZS={0.7:('#CC79A7','v'),1.0:('black','o'),1.4:('#56B4E9','D')}
for v,(c,m) in ZS.items(): draw(ax[0,0],base&(z==v),fn,c,m)
ax[0,0].set(xlabel='Filter natural frequency [Hz]')
ax[0,0].legend(handles=[L([],[],color=c,marker=m,ls='-',label=r'$\zeta=%g$'%v) for v,(c,m) in ZS.items()],loc='upper right',title='Damping',title_fontsize=6.5)
for v,(c,m) in ST.items():
    draw(ax[0,1],base&(fn==v),z,c,m); draw(ax[1,0],(kp==4)&(amp==.06)&(fn==v)&(z==1),f1,c,m)
ax[0,1].set(xlabel=r'Damping ratio $\zeta$'); ax[1,0].set(xlabel='Highest input frequency [Hz]')
for v,(c,m) in ST.items(): draw(ax[1,1],(f1==1)&(amp==.1)&(fn==v)&(z==1),kp,c,m)
ax[1,1].set_xscale('log',base=2); ax[1,1].set_xticks([1,2,4,8],['1','2','4','8']); ax[1,1].set(xlabel=r'Tracking gain $K_p$ [s$^{-1}$]')
for k,a in enumerate(ax.flat): a.set_ylabel('Delay [ms]'); panel(a,'(%s)'%'abcd'[k])
h=[L([],[],color=c,marker=m,ls='-',label=f'{v:g} Hz filter') for v,(c,m) in ST.items()]
h+=[L([],[],color='0.3',label='Filter delay'),L([],[],color='0.3',ls=':',lw=1.2,label='Total delay'),L([],[],color='0.3',ls='--',lw=.8,label=r'$2\zeta/\omega_n$')]
fig.get_layout_engine().set(rect=(0,0,1,.92)); fig.legend(handles=h,loc='upper center',ncol=6,bbox_to_anchor=(.5,1.0)); save(fig,'e2_delay')
# ---------------------------------------------------------------- Fig: E3 parameter sweep
S={}
for l in open(H+'/data_e3/e3_stats.txt').read().splitlines()[1:]:
    p=l.split(); v=re.findall(r'([\d.]+)\+-\s*([\d.]+)',l); S[p[0]]=[(float(a),float(b)) for a,b in v]
Pm=(('dls',(.01,.05,.1,.2),.05,r'DLS damping $\lambda$'),('null',(0,.25,.5,1),.5,'Null-space gain [s$^{-1}$]'),
   ('scale',(.5,1,1.5,2),2,'Workspace scale $s$'),('vmax',(.1,.2,.35,.5),.5,'Joint speed limit [rad/s]'),('kp',(1,2,3,4),3,'Correction gain [s$^{-1}$]'))
def acc_rows(name):
    v=[]
    for f in sorted(glob.glob(f'{H}/data_e3/e3_{name}_rep??.npz')):
        d=np.load(f); js=d['joint_states']; t=d['commands'][:,0]; g=np.arange(t[0],t[-1],0.002)
        v.append(np.mean([np.sqrt(np.mean(np.gradient(np.interp(g,js[:,1],js[:,8+j]),0.002)**2)) for j in range(6)]))
    assert len(v)==3,(name,len(v))
    return np.mean(v), stats.t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
fig,ax=plt.subplots(3,5,figsize=(FULL,3.4),sharex='col',sharey='row',constrained_layout=True)
for k,(key,xs,dflt,label) in enumerate(Pm):
    names=['baseline' if v==dflt else f'{key}{v:g}' for v in xs]
    for row,col in ((0,0),(1,1)):
        a=ax[row,k]; a.errorbar(xs,[S[nm][col][0] for nm in names],yerr=[S[nm][col][1] for nm in names],color=BLUE,marker='o',capsize=2.5,elinewidth=.9,ecolor='black',lw=1.1)
        a.axvline(dflt,color=ORANGE,ls=':',lw=1.0)
    A3=[acc_rows(nm) for nm in names]
    ax[2,k].errorbar(xs,[m for m,_ in A3],yerr=[c for _,c in A3],color=BLUE,marker='o',capsize=2.5,elinewidth=.9,ecolor='black',lw=1.1)
    ax[2,k].axvline(dflt,color=ORANGE,ls=':',lw=1.0)
    ax[2,k].set_xlabel(label); panel(ax[0,k],'(%s)'%'abcde'[k])
ax[0,0].set_ylabel('Delay [ms]'); ax[1,0].set_ylabel('Tool error [mm]'); ax[2,0].set_ylabel('RMS accel. [rad/s$^2$]')
for a in ax[:,0]: a.set_ylim(bottom=0)
save(fig,'e3_sensitivity')
# ---------------------------------------------------------------- Figs: E4 sinusoid trace and saturation
sys.path.insert(0,H); import analyze_e4_sine as A
R=collections.defaultdict(list)
for p in sorted(glob.glob(H+'/data_e4_sine/e4_sine_*.npz')):
    r=A.analyse(p); r['path']=p; R[(r['axis'],r['f_cmd'])].append(r)
v=R[('vertical',0.5)]; r0=min(v,key=lambda r:abs(r['delay_e2e']-np.mean([q['delay_e2e'] for q in v])))
d=np.load(r0['path']); c=d['commands']; t=c[:,0]-c[0,0]; k=t>6; t=t[k]; c=c[k]
tip=c[:,25:28]*100; Ap=c[:,16:19]*100; T=c[:,13:16]*100
uL=np.linalg.svd(tip-tip.mean(0),full_matrices=False)[2][0]; u=np.linalg.svd(Ap-Ap.mean(0),full_matrices=False)[2][0]
xx=tip@uL; xx-=xx.mean(); y=Ap@u; y-=y.mean(); zz=T@u; zz-=zz.mean()
if np.dot(xx,y)<0: y,zz=-y,-zz
fig,(a,b)=plt.subplots(2,1,figsize=(COL,2.5),sharex=True,gridspec_kw={'height_ratios':[3,1.3]},constrained_layout=True)
s=(t>t[0]+6)&(t<t[0]+14); tt=t[s]-t[s][0]
a.plot(tt,1.5*xx[s],'-',color=BLUE,lw=1.1,label=r'Leader tip $\times$ 1.5'); a.plot(tt,y[s],'-',color=ORANGE,lw=1.1,label='Tool (measured)'); a.plot(tt,zz[s],':',color='k',lw=1.0,label='Filtered target')
a.set_ylabel('Position [cm]')
h,l=a.get_legend_handles_labels(); fig.get_layout_engine().set(rect=(0,0,1,.93)); fig.legend(h,l,loc='upper center',ncol=3,columnspacing=.8,handlelength=1.6,bbox_to_anchor=(.5,1.0))
b.plot(tt,(y-zz)[s]*10,color='k',lw=.9); b.set_ylabel('Tool $-$ target [mm]'); b.set_xlabel('Time [s]')
for a in (a,b): a.yaxis.set_label_coords(-0.11,0.5)
save(fig,'e4_sine_trace')
bad=[]
for dname in ('data_e4_sine_oversized','data_e4_sine_saturated'):
    for p in sorted(glob.glob(f'{H}/{dname}/*.npz')):
        r=A.analyse(p); r['f_cmd']=float(os.path.basename(p).split('Hz')[0].split('_')[-1])
        if abs(r['f']/r['f_cmd']-1)<0.15: bad.append(r)
good=[r for vv in R.values() for r in vv]; sp=lambda r:2*np.pi*r['f']*r['amp']*1.5
fig,ax3=plt.subplots(1,3,figsize=(FULL,2.4),constrained_layout=True)
for k,(a,key,yl) in enumerate(((ax3[0],'delay_e2e','Leader-to-tool delay [ms]'),(ax3[1],'err','RMS tracking error [mm]'))):
    a.scatter([sp(r) for r in good],[r[key] for r in good],c=BLUE,s=10,label=f'Valid runs (n = {len(good)})')
    a.scatter([sp(r) for r in bad],[r[key] for r in bad],facecolors='white',edgecolors=ORANGE,s=15,marker='s',linewidths=.9,label=f'Follower saturated (n = {len(bad)})')
    a.set_xlabel(r'Peak tool speed $2\pi f A s$ [cm/s]'); a.set_ylabel(yl); panel(a,'(%s)'%'ab'[k])
ax3[0].set_ylim(0,350); ax3[1].set_yscale('log'); ax3[0].axhline(166,color='k',lw=.7,ls='-.',alpha=.6); ax3[0].legend(loc='upper left')
runs={k:sorted(glob.glob(f'{H}/data_sing/sing_{k}_??????.npz')) for k in ('near','past')}
a=ax3[2]
for k,col,lab in (('past',ORANGE,'66 cm reach'),('near',BLUE,'64 cm reach')):
    for i,f in enumerate(runs[k]):
        d=np.load(f); c=d['commands']; cond=c[:,14]; err=1000*np.linalg.norm(c[:,8:11]-c[:,11:14],axis=1); out=np.arange(len(c))<int(np.argmax(cond))
        a.plot(cond[out],err[out],color=col,lw=1.1,label=lab if i==0 else None)
a.axvline(40,color='black',ls=':',lw=.8); a.set_xlabel('Jacobian condition number'); a.set_ylabel('Tool tracking error [mm]'); a.legend(loc='upper left'); panel(a,'(c)')
save(fig,'e4_sine_saturation')
# ---------------------------------------------------------------- Fig: near-singular reach, error vs condition number
runs={k:sorted(glob.glob(f'{H}/data_sing/sing_{k}_??????.npz')) for k in ('near','past')}
fig,a=plt.subplots(figsize=(COL,2.0),constrained_layout=True)
for k,col,lab in (('past',ORANGE,'66 cm reach'),('near',BLUE,'64 cm reach')):
    for i,f in enumerate(runs[k]):
        d=np.load(f); c=d['commands']; cond=c[:,14]; err=1000*np.linalg.norm(c[:,8:11]-c[:,11:14],axis=1); out=np.arange(len(c))<int(np.argmax(cond))
        a.plot(cond[out],err[out],color=col,lw=1.1,label=lab if i==0 else None)
a.axvline(40,color='black',ls=':',lw=.8); a.set_xlabel('Jacobian condition number'); a.set_ylabel('Tool tracking error [mm]'); a.legend(loc='upper left')
save(fig,'reach_error_vs_condition')
# ---------------------------------------------------------------- Fig: trajectory-controller time horizon
hz=load('data_wrist_1/horizon_*_rep??.npz',(3,),lambda m:m['horizon']*10); hx=sorted(hz)
fp=load('data/e1_fpos_filt0_*_rep??.npz',(3,),lambda m:0)[0][0]
fig,ax=plt.subplots(3,1,figsize=(COL,3.2),sharex=True,constrained_layout=True)
for i,(a,l) in enumerate(zip(ax,('Delay [ms]','RMSE [mrad]','RMS accel. [rad/s$^2$]'))):
    a.errorbar(hx,[hz[k][0][i] for k in hx],yerr=[hz[k][1][i] for k in hx],color=ORANGE,marker='s',capsize=2.5,lw=1.1,elinewidth=.9,ecolor='black',label='Trajectory')
    a.axhline(fp[i],color=BLUE,ls='--',lw=1.0,label='Forward position')
    a.set_ylabel(l); a.set_ylim(bottom=0); panel(a,'(%s)'%'abc'[i])
    print('horizon panel',i,[(k,round(float(hz[k][0][i]),2),round(float(hz[k][1][i]),2)) for k in hx],'fpos',round(float(fp[i]),2))
ax[0].legend(loc='upper left'); ax[2].set_xlabel('Time horizon of each goal [ms]'); ax[2].set_xticks(hx)
for a in ax: a.yaxis.set_label_coords(-0.11,0.5)
save(fig,'horizon')
# ---------------------------------------------------------------- Fig: hand-driven controller comparison (forward--back, 0.5 Hz)
SETS=(('data_e4_sine','Forward\nvelocity',GREEN,''),('data_e4_sine_forward_position_final','Forward\nposition',BLUE,'////'),
      ('data_e4_sine_position_integrated','Traj.\n(prev. goal)',ORANGE,''),('data_e4_sine_position','Traj.\n(meas. pos.)','#CC79A7','xx'))
fig,ax=plt.subplots(1,4,figsize=(FULL,2.2),constrained_layout=True,gridspec_kw={'width_ratios':[1,1,1,1.7]})
for n,(dname,lab,col,hatch) in enumerate(SETS):
    files=sorted(p for p in glob.glob(f'{H}/{dname}/e4_sine_forward_0.5Hz*.npz') if 'ABORTED' not in p)
    rr=[A.analyse(p) for p in files]; assert len(rr)==4,(dname,len(rr))
    V=np.array([[r['delay_e2e'],r['err'],r['acc']] for r in rr]); mu=V.mean(0); ci=stats.t.ppf(.975,3)*V.std(0,ddof=1)/2
    amp,ratio,clamp,ps=[],[],[],[]
    for p in files:
        d=np.load(p); c=d['commands']; js=d['joint_states']; t=c[:,0]-c[0,0]; k=t>=6; tk=t[k]
        M=np.c_[np.cos(np.pi*tk),np.sin(np.pi*tk),np.ones_like(tk)]
        am=lambda X:np.linalg.norm(np.linalg.lstsq(M,X,rcond=None)[0][:2])*100
        amp.append(am(c[k,25:28])); ratio.append(am(c[k,16:19])/am(c[k,13:16])); clamp.append(100*np.mean(c[k,23]>0))
        g=np.arange(c[0,0]+6,c[-1,0],1/FS)
        for j in range(6):
            q=np.interp(g,js[:,1],js[:,8+j]); fr,pp=signal.welch(q-q.mean(),FS,window='hann',nperseg=NPS,noverlap=NPS//2,detrend=False); ps.append(pp)
    P_=np.mean(ps,0); band=(fr>=5)&(fr<=60)
    print(dname,'delay %.1f+-%.1f err %.1f+-%.1f acc %.1f+-%.1f'%tuple(np.ravel(list(zip(mu,ci)))),'amp %.1f-%.1f mean %.1f'%(min(amp),max(amp),np.mean(amp)),
          'tool/target %.2f-%.2f'%(min(ratio),max(ratio)),'clamp %.0f-%.0f%%'%(min(clamp),max(clamp)),'psd5-60 %.2e'%np.mean(P_[band]))
    for i in range(3):
        ax[i].bar(n,mu[i],.65,yerr=ci[i],facecolor=col if not hatch else '#F2F2F2',edgecolor=col,hatch=hatch,linewidth=.8,capsize=2.5,error_kw=dict(lw=.9,capthick=.9))
    ax[3].semilogy(fr,P_,color=col,lw=.9,label=lab.replace('\n',' '))
for i,(a,yl) in enumerate(zip(ax,('Delay [ms]','Tool tracking error [mm]','RMS accel. [rad/s$^2$]','PSD [rad$^2$/s$^2$/Hz]'))):
    a.set_ylabel(yl); panel(a,'(%s)'%'abcd'[i])
for a in ax[:3]: a.set_xticks(range(4),['Velocity','Position','Traj. prev.','Traj. meas.'],rotation=40,ha='right')
ax[3].set_xlim(0,125); ax[3].set_xlabel('Frequency [Hz]')
fig.get_layout_engine().set(rect=(0,0,1,.92)); h_,l_=ax[3].get_legend_handles_labels(); fig.legend(h_,l_,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.0))
save(fig,'e4_controllers')
print(sorted(os.listdir(OUT)))
