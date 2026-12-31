"""Integrated displacement of the isolation layer against an independent measurement (Section 4.1 of the revised manuscript).
Reference = foundation displacement (unprocessed 10 Hz GPS positions) - table displacement (transducer, "Long Displacement fbk").
No accelerometer is used in the reference, except to find the time lag of each record. Both data sets are public (DesignSafe, nees.public):
  NEES-2013-1181.groups/Experiment-1/Trial-*/Rep-1/Unprocessed_Data/ShakeTable_<date>.txt    doi:10.4231/D3V97ZR5H
  NEES-2009-0722.groups/Experiment-1/Trial-*/Rep-1/Converted_Data/AsciiFiles/<motion>.txt    doi:10.4231/D38W38349
Save the 11 files in one folder and run: python direct_displacement.py <folder>
The station FNNW is used. The authors of the GPS data classify FNSW as bad in ICA50 and ICA140 (add FNSW as second argument to see it).
If the baseline runs of ModIDL are in runs/, their errors are also computed. All the signals are filtered between 0.15 and 2 Hz.
"""
import os,sys,datetime as D,numpy as np
from scipy.signal import butter,sosfiltfilt,correlate
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from loop import slope,velocity_ratio,WEIGHT
from data import load_record
FILES={'CNP100':('041612','CNP_100'),'LAC100':('041612','LAC_100'),'SP100':('041712','SP_100'),'ICA50':('042612','ICA_50p'),'ICA100':('042712_1','ICA100p'),'ICA140':('042712_2','ICA140p')}
DAY={'CNP100':(22.8,23.2),'LAC100':(23.5,23.9)}   # both records are in the same GPS file: hours to search
B=butter(4,[.15,2],'band',fs=100,output='sos');LP=butter(4,2,fs=100,output='sos');V=butter(4,[.3,5],'band',fs=100,output='sos');bp=lambda x:sosfiltfilt(B,x)
shear=lambda a:sosfiltfilt(LP,-(WEIGHT[:,None]/9.81*a).sum(0));rms=lambda x:float(np.sqrt((x**2).mean()))
def gps(D_,f,st):
    T=[];X=[]
    for l in open(os.path.join(D_,f'ShakeTable_{f}.txt')):
        q=l.split()
        if len(q)>=8 and q[2]==st:h,m,s=q[4].split(':');T.append(3600*int(h)+60*int(m)+float(s));X.append(float(q[6]))   # east component
    T,X=np.array(T),np.array(X)
    if (T%1==0).all():   # labels rounded to the second, 10 samples per second; incomplete seconds are discarded
        s,i,n=np.unique(T,return_index=True,return_counts=True);k=n==10;T=(s[k,None]-.5+np.arange(10)*.1).ravel();X=np.concatenate([X[b:b+10] for b in i[k]])
    return T,X
def table(D_,c):
    h=open(os.path.join(D_,FILES[c][1]+'.txt'),encoding='latin1').readlines();dt=float(h[0].split()[1]);j=next(k for k in range(6) if 'Long Displacement fbk' in h[k])
    i=[q.strip() for q in h[j].split('\t')].index('Long Displacement fbk');m=np.array([float(l.split()[i]) for l in h[j+2:] if len(l.split())>i])*.0254;return np.arange(len(m))*dt,m
def table_on_record(D_,c,ug):
    """Displacement of the table at the times of the record; the lag maximizes the correlation of the velocities (0.3 to 5 Hz)."""
    t,m=table(D_,c);v=np.gradient(m,t[1]);tr=np.arange(len(ug))*.01;t1=np.arange(0,t[-1],.01);w=sosfiltfilt(V,np.interp(t1,t,v));r=sosfiltfilt(V,np.cumsum(ug-ug.mean())*.01)
    X=correlate(w,r,'full');L=(np.argmax(abs(X))-len(r)+1)*.01
    def co(q):
        k=(tr+q>0)&(tr+q<t1[-1]);return np.corrcoef(np.interp(tr[k]+q,t1,w),r[k])[0,1]
    s=np.sign(co(L));L=minimize_scalar(lambda q:-s*co(q),bounds=(L-.02,L+.02),method='bounded',options=dict(xatol=1e-5)).x;return s*np.interp(tr+L,t,m)
def compare(D_,c,st):
    a,d,ug=(np.asarray(q,float) for q in load_record(c)[:3])
    if abs(a).std()<abs(d).std():a,d=d,a
    u=d[5];e=np.cumsum(a[0]**2);k=slice(*np.searchsorted(e/e[-1],[.05,.95]));tr=np.arange(len(u))*.01;m=table_on_record(D_,c,ug);t,x=gps(D_,FILES[c][0],st)
    if c in DAY:w=(t>3600*DAY[c][0])&(t<3600*DAY[c][1]);t,x=t[w],x[w]
    sp=CubicSpline(t,x-x.mean());tu=np.arange(t[0],t[-1],.01);ref=bp(u+m);X=correlate(bp(sp(tu)),ref,'valid');i=np.argmax(abs(X));s=np.sign(X[i]);at=lambda q:s*sp(np.clip(tr+q,t[0],t[-1]))
    q=minimize_scalar(lambda q:rms((bp(at(q))-ref)[k]),bounds=(tu[i]-.06,tu[i]+.06),method='bounded',options=dict(xatol=1e-4)).x
    y,ui=bp(at(q)-m),bp(u);noise=bp(sp(np.arange(q-32,q-2,.01)))[200:-200].std();S=slope(shear(a),ui)[k];R=slope(shear(a),y)[k];ok=(velocity_ratio(ui)[k]>=.6)&(S>0)
    o=dict(lag=q,nrmse=rms((y-ui)[k])/y[k].std(),rms_mm=1e3*rms((y-ui)[k]),noise_mm=1e3*noise,gain=(y[k]@ui[k])/(ui[k]@ui[k]),slope=100*np.median(abs(R[ok]/S[ok]-1)),bias=100*np.median(R[ok]/S[ok]-1));M=[]
    for r in range(3):
        p=f'runs/{c}_base_nm2_hd64_phismooth0.2_cnn1_s{r}.npz'
        if not os.path.exists(p):continue
        z=np.load(p);n=z['dt'].shape[1];j=min(range(len(u)-n+1),key=lambda v:abs(z['dt'][5]-u[v:v+n]).max());w=slice(j,j+n);dp=bp(z['d'][5].astype(float));P=slope(shear(z['a'].astype(float)),dp);e=np.cumsum(z['at'][0].astype(float)**2);h=slice(*np.searchsorted(e/e[-1],[.05,.95]));l=[]
        for v in(ui[w],y[w]):
            K=slope(shear(a[:,w]),v)[h];g=(velocity_ratio(v)[h]>=.6)&(K>0);l+=[100*np.median(abs(P[h][g]/K[g]-1)),rms((dp-v)[h])/v[h].std()]
        M.append(l)
    if M:o.update(zip(('modidl_slope_int','modidl_nrmse_int','modidl_slope_gps','modidl_nrmse_gps'),np.mean(M,0)))
    return o,y,ui,shear(a),k
if __name__=='__main__':
    R=[]
    for c in FILES:
        o=compare(sys.argv[1],c,(sys.argv[2:] or ['FNNW'])[0])[0];R.append(list(o.values()));print(c,' '.join(f'{k}={v:.3f}' for k,v in o.items()),flush=True)
    print('mean',np.round(np.mean(R,0),3)[1:])
