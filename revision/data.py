"""Loads the BNCS records with one physical order for all of them: DOF1 = roof, ..., DOF6 = slab above the isolators.
In data/ the channels of ICA50, ICA100, and ICA140 are stored in the opposite order; it is corrected here.
The signals are resampled from 200 Hz to 100 Hz. WEIGHT holds the floor weights in kN.
"""
import numpy as np, os
from scipy.signal import resample
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'); FS=100; W=100
CUT={'CNP100':(2,39),'LAC100':(2,49),'SP100':(6,171),'ICA50':(10,179),'ICA100':(10,179),'ICA140':(10,179)}
WEIGHT=np.array([593.3,1078.1,1036.3,703,674,2275.1])
def load_record(c,super_=False):
    if c.startswith('sint_'):
        z=np.load(os.path.join('runs',c+'.npz'));m=len(z['u'])//W*W;return z['a'][:,:m],z['d'][:,:m],z['u'][:m],z['g'][:m]
    p=os.path.join(R,'BI-BNCS_'+c); q=lambda n:np.loadtxt(os.path.join(p,n+'.txt'))
    o=range(1,7) if c.startswith('ICA') else range(6,0,-1)
    a=np.array([q(f'a{i}') for i in o]); d=np.array([q(f'd{i}') for i in o]); u=q('u')
    assert d[0].std()>d[5].std(), 'channel order'
    n=len(u)//2; a,d,u=resample(a,n,axis=1),resample(d,n,axis=1),resample(u,n)
    g=np.load(os.path.join(p,f'lstm_features_{c}V2.npy'))
    i,j=CUT[c][0]*FS,min(CUT[c][1]*FS,n); g=g[i//W:j//W].reshape(-1)
    a,d,u=a[:,i:j],d[:,i:j],u[i:j]; m=len(u)//W*W; a,d,u,g=a[:,:m],d[:,:m],u[:m],g[:m]
    if super_: u=a[5].copy(); a=a[:5]; d=d[:5]-d[5]
    return a,d,u,g
nrmse=lambda p,t:np.sqrt(((p-t)**2).mean(-1)/t.var(-1))
