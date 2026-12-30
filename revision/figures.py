"""Figures of the results section: responses, frequencies, damping ratios, mode shapes, and isolation loops.
python figures.py [CONFIGURATION]   reads results/RECORD_base_CONFIGURATION.npz (or runs/) and writes figures/*.png"""
import os,sys
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np
from data import WEIGHT,nrmse
plt.rcParams.update({'font.size':9,'font.style':'italic','axes.grid':True,'grid.linestyle':':','savefig.dpi':220})
CONF=sys.argv[1] if len(sys.argv)>1 else 'nm2_hd64_phismooth0.2_cnn1_s0'
RECORDS=('CNP100','SP100','ICA140');os.makedirs('figures',exist_ok=True)
def load(c):
    p=[f'{q}/{c}_base_{CONF}.npz' for q in('results','runs')];z=np.load(next(x for x in p if os.path.exists(x)));return {k:z[k].astype(float) for k in z.files}
Z={c:load(c) for c in RECORDS};nm=len(Z['SP100']['f']);time=lambda z:(np.arange(len(z['ug']))+100)/100
shear=lambda a:-(WEIGHT[:,None]*a).sum(0)                     # kN: weights in kN, accelerations in g
g=lambda q:np.gradient(q,.01)
def save(f,n):f.savefig(f'figures/{n}.png');plt.close(f);print(n)
def response(k,label,name,u):
    f,ax=plt.subplots(3,1,figsize=(9.2,6.6),layout='constrained')
    for x,c in zip(ax,RECORDS):
        z=Z[c];x.plot(time(z),z[k+'t'][5]/u,color='.5',lw=2.4,label='Measured');x.plot(time(z),z[k][5]/u,'b',lw=.9,label='ModIDL')
        x.set_title(f"{c}, NRMSE = {nrmse(z[k][5],z[k+'t'][5]):.2f}",fontsize=9);x.set_ylabel(label);x.set_xlim(0,time(z)[-1])
    ax[2].set_xlabel('Time (s)');ax[0].legend(ncol=2);save(f,name)
def history(rows,name):
    f,ax=plt.subplots(len(rows)+1,3,figsize=(9.2,1.5*len(rows)+1.4),layout='constrained',sharex='col',sharey='row',squeeze=False)
    for j,c in enumerate(RECORDS):
        z=Z[c]
        for i,(h,l) in enumerate(rows):
            for m,y in enumerate(h(z)):ax[i,j].plot(time(z),y,lw=.8,label=f'Mode {m+1}')
            ax[i,0].set_ylabel(l)
        ax[-1,j].plot(time(z),z['ug']/9.81,'k',lw=.5);ax[-1,j].set_xlabel('Time (s)');ax[0,j].set_title(c)
    ax[-1,0].set_ylabel(r'$\ddot u_g$ (g)')
    if len(rows[0][0](z))>1:ax[0,0].legend(fontsize=7)
    save(f,name)
def loops():
    f,ax=plt.subplots(1,3,figsize=(9.2,3.2),layout='constrained')
    for x,c in zip(ax,RECORDS):z=Z[c];x.plot(z['dt'][5],shear(z['at']/9.81),color='navy',lw=1.8,label='Measured');x.plot(z['d'][5],shear(z['a']/9.81),'r--',lw=1,label='ModIDL');x.set_title(c);x.set_xlabel('$u_6$ (m)')
    ax[0].set_ylabel('$Q_6$ (kN)');ax[0].legend();save(f,'isolation_loops')
def slope():
    """Slope of the loop, SP100, 25.6 to 27.6 s. Points below 25% of the peak velocity of each half cycle are excluded."""
    z=Z['SP100'];s=slice(2460,2660);v=g(z['dt'][5]);ok=np.zeros(len(v),bool);c=np.r_[0,np.where(np.diff(np.sign(v))!=0)[0]+1,len(v)]
    for p,q in zip(c,c[1:]):ok[p:q]=abs(v[p:q])>=.25*abs(v[p:q]).max()
    f,ax=plt.subplots(1,2,figsize=(9.2,3.4),layout='constrained')
    for d,a,k,w,l in(('dt','at','.5',3,'Measured'),('d','a','b',1.4,'ModIDL')):
        Q=shear(z[a]/9.81);u=z[d][5];ax[0].plot(u[s],Q[s],color=k,lw=w,label=l);ax[1].plot(time(z)[s],(np.where(ok,g(Q),np.nan)/np.where(ok,g(u),1)/1e3)[s],color=k,lw=w)
    ax[0].set(xlabel='$u_6$ (m)',ylabel='$Q_6$ (kN)');ax[1].set(xlabel='Time (s)',ylabel='$dQ_6/du_6$ (MN/m)');ax[1].set_ylim(0);ax[0].legend();save(f,'tangent_stiffness')
response('a',r'$\ddot u_6^t$ (g)','acceleration',9.81);response('d','$u_6$ (m)','displacement',1)
history([(lambda z,m=m:z['f'][m:m+1],f'$f_{m+1}$ (Hz)') for m in reversed(range(nm))],'frequency')
history([(lambda z,m=m:100*z['xi'][m:m+1],rf'$\xi_{m+1}$ (%)') for m in reversed(range(nm))],'damping')
history([(lambda z,d=d:z['phi'][:,d],rf'$\Phi_{d+1}$') for d in(0,2,5)],'mode_shapes');loops();slope()
