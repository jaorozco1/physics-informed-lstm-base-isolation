"""Integrated displacement of the isolation layer against a direct measurement (Section 4.1 of the revised manuscript).
Direct measurement = foundation displacement (GPS stations FNNW and FNSW) - table displacement (transducer, "Long Displacement fbk").
Both data sets are public (DesignSafe, nees.public):
  NEES-2013-1181.groups/Experiment-1/Trial-*/Rep-1/Converted_Data/<date>.<motion>.ISO.<station>.txt   doi:10.4231/D3V97ZR5H
  NEES-2009-0722.groups/Experiment-1/Trial-*/Rep-1/Converted_Data/AsciiFiles/<motion>.txt             doi:10.4231/D38W38349
Save the 18 files in one folder and run: python direct_displacement.py <folder>
"""
import os,sys,numpy as np
from scipy.signal import butter,sosfiltfilt,correlate
from scipy.optimize import minimize_scalar
from loop import slope,velocity_ratio,WEIGHT
from data import load_record
FILES={'CNP100':('20120416.CNP100','CNP_100'),'LAC100':('20120416.LAC100','LAC_100'),'SP100':('20120417.SAN100','SP_100'),'ICA50':('20120426.ICA050','ICA_50p'),'ICA100':('20120427.ICA100','ICA100p'),'ICA140':('20120427.ICA140','ICA140p')}
BP=butter(4,[.3,5],'band',fs=100,output='sos');HP=butter(4,.15,'high',fs=100,output='sos')
shear=lambda a:-(WEIGHT[:,None]/9.81*a).sum(0)
def gps(D,c,st):
    z=np.loadtxt(os.path.join(D,f'{FILES[c][0]}.ISO.{st}.txt'),skiprows=2,usecols=(0,2,5));return z[:,0]-z[0,0],z[:,1],z[:,2]   # time, east displacement and velocity
def table(D,c):
    h=open(os.path.join(D,FILES[c][1]+'.txt'),encoding='latin1').readlines();dt=float(h[0].split()[1]);j=next(k for k in range(6) if 'Long Displacement fbk' in h[k])
    i=[q.strip() for q in h[j].split('\t')].index('Long Displacement fbk');m=np.array([float(l.split()[i]) for l in h[j+2:] if len(l.split())>i])*.0254;return np.arange(len(m))*dt,m,np.gradient(m,dt)
def sync(t,v,ref):
    """Lag and sign that maximize the correlation of two velocities between 0.3 and 5 Hz."""
    tr=np.arange(len(ref))*.01;t1=np.arange(0,t[-1],.01);w,r=sosfiltfilt(BP,np.interp(t1,t,v)),sosfiltfilt(BP,ref);X=correlate(w,r,'full');L0=(np.argmax(abs(X))-len(r)+1)*.01
    def co(L):
        k=(tr+L>0)&(tr+L<t1[-1]);return np.corrcoef(np.interp(tr[k]+L,t1,w),r[k])[0,1]
    s=np.sign(co(L0));return minimize_scalar(lambda L:-s*co(L),bounds=(L0-.02,L0+.02),method='bounded',options=dict(xatol=1e-5)).x,s
def direct(D,c):
    a,d,ug=(np.asarray(q,float) for q in load_record(c)[:3])
    if abs(a).std()<abs(d).std():a,d=d,a
    tr=np.arange(a.shape[1])*.01;I=lambda x:np.cumsum(x-x.mean())*.01;at=lambda t,x,v,ref:(lambda L,s:s*np.interp(tr+L,t,x))(*sync(t,v,ref))
    m=at(*table(D,c),I(ug));o=[at(*gps(D,c,st),I(a[5]))-m for st in('FNNW','FNSW')];return a,d[5],np.mean([sosfiltfilt(HP,q-q.mean()) for q in o],0)
if __name__=='__main__':
    for c in FILES:
        a,u,x=direct(sys.argv[1],c);e=np.cumsum(a[0]**2);k=slice(*np.searchsorted(e/e[-1],[.05,.95]));q=slope(shear(a),u)[k];ok=(velocity_ratio(u)[k]>=.6)&(q>0)
        r=(u-x)[k];print(f'{c}: NRMSE {np.sqrt(((r-r.mean())**2).mean()/x[k].var()):.3f}, change of the slope {100*np.median(abs(slope(shear(a),x)[k][ok]/q[ok]-1)):.1f}%',flush=True)
