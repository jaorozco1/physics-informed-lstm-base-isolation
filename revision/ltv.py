"""Linear time-varying system with known frequencies, damping ratios, and mode shapes (Section 4.13 of the revised manuscript).
Two modes and six levels. The response is computed with RK4 and dt/8, not with the Newmark scheme of ModIDL.
python ltv.py generate          writes runs/sint_<record>l.npz (slow trend) and runs/sint_<record>o.npz (trend and oscillation in each cycle),
                                and runs/sint_<record>n.npz (slow trend with noise),
                                and runs/sint_<record>m.npz (trend and oscillation in each cycle, with noise)
python modidl_jax.py --record sint_SP100o --seed 0            identification (add --const fxi for constant parameters per window)
python ltv.py evaluate          median errors and correlation of the identified parameters during strong motion
"""
import os,sys,numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import butter,sosfiltfilt
from data import load_record
RECORDS=('CNP100','LAC100','SP100','ICA50','ICA100','ICA140');dt=.01;n=8
P1=np.array([1.0847, 1.0635, 1.0369, 0.9989, 0.9553, 0.9129]);PHI=np.array([P1,1-P1])
def properties(ug,osc):
    """Properties that vary with the intensity of the motion; osc adds an oscillation in each cycle of the first mode."""
    s=gf(ug**2,150)**.5;s=np.maximum.accumulate(s)*.5+s*.5;s/=s.max();t=np.arange(len(ug))*dt
    f=np.array([.62-.22*s,2.7-.2*s]);x=np.array([.06+.12*s,.03+.02*s])
    if osc:th=4*np.pi*np.cumsum(f[0])*dt;f[0]*=1+.15*np.cos(th);x[0]+=.05*np.sin(th)*np.minimum(1,x[0]/.1)
    return f,x
def generate(c,tag):
    ug,g=load_record(c)[2:];f,x=properties(ug,tag=='o');N=len(ug);tt=np.arange((N-1)*2*n+1)/(2*n);I=lambda q:np.interp(tt,np.arange(N),q);h=dt/n;U=I(ug);Y=[];A=[]
    for m in(0,1):
        w=2*np.pi*I(f[m]);k,cc=w*w,2*I(x[m])*w;y=np.zeros(2);D=lambda y,i:np.array([y[1],-U[i]-cc[i]*y[1]-k[i]*y[0]]);o=np.zeros((N,2))
        for i in range(0,len(tt),2):
            if i%(2*n)==0:o[i//(2*n)]=y[0],D(y,i)[1]
            if i+2>=len(tt):break
            a=D(y,i);b=D(y+h/2*a,i+1);e=D(y+h/2*b,i+1);y=y+h/6*(a+2*b+2*e+D(y+h*e,i+2))
        Y.append(o[:,0]);A.append(o[:,1])
    d=PHI.T@np.array(Y);a=PHI.T@np.array(A)+ug
    os.makedirs('runs',exist_ok=True);np.savez(f'runs/sint_{c}{tag}.npz',d=d,a=a,f=f,xi=x,phi=PHI,u=ug,g=g)
def noise(c,base='l',tag='n',seed=0):
    """White noise with an rms of 5% in the accelerations; its double integral, high-pass filtered at 0.15 Hz, is added to the displacements."""
    R=dict(np.load(f'runs/sint_{c}{base}.npz'));r=np.random.default_rng(seed+RECORDS.index(c));a=R['a'];e=r.normal(size=a.shape)*.05*a.std(1,keepdims=True);N=a.shape[1]
    F=np.fft.rfftfreq(2*N,dt);H=np.where(F>.15,-1/(2*np.pi*np.maximum(F,1e-9))**2,0);y=np.fft.irfft(np.fft.rfft(e,2*N)*H,2*N)[:,:N]
    R['a']=a+e;R['d']=R['d']+sosfiltfilt(butter(4,.15,'high',fs=100,output='sos'),y);np.savez(f'runs/sint_{c}{tag}.npz',**R)
def evaluate(c,tag):
    if not os.path.exists(f'runs/sint_{c}{tag}.npz'):return
    R=np.load(f'runs/sint_{c}{tag}.npz')
    for s in range(3):
        p=f'runs/sint_{c}{tag}_base_nm2_hd64_phismooth0.2_cnn1_s{s}.npz'
        if not os.path.exists(p):continue
        z=np.load(p);j=slice(100,100+z['f'].shape[1]);e=np.cumsum(z['at'][-1].astype(float)**2);k=slice(*np.searchsorted(e/e[-1],[.05,.95]));f,x,F,X=(q[:,k] for q in(z['f'],z['xi'],R['f'][:,j],R['xi'][:,j]))
        print(f'{c}{tag} run {s}: f1 {100*np.median(abs(f[0]/F[0]-1)):.1f}% (r {np.corrcoef(f[0],F[0])[0,1]:.2f}), xi1 {100*np.median(abs(x[0]-X[0])):.1f} points (r {np.corrcoef(x[0],X[0])[0,1]:.2f}), f2 {100*np.median(abs(f[1]/F[1]-1)):.1f}%')
if __name__=='__main__':
    for c in sys.argv[2:] or RECORDS:
        if sys.argv[1]=='generate':generate(c,'l');generate(c,'o');noise(c);noise(c,'o','m',100)
        else:[evaluate(c,tag) for tag in 'lonm']
