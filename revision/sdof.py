"""SDOF system with an exact tangent stiffness (Section 4.13 of the revised manuscript).
Total mass of the building on four isolators, Wen model calibrated with the cyclic tests of the bearings. No viscous damping.
python sdof.py generate          writes runs/sint_<record>s.npz for the six records
python modidl_jax.py --record sint_SP100s --nm 1 --phi fixed --seed 0            identification (add --const fxi for constant parameters per window)
python sdof.py evaluate          error of the slope of the loop, NRMSE, and difference between identified and tangent frequencies
python sdof.py imposed           tangent frequency imposed in the modal equation: required damping ratio and best damping ratio within 1-40%
"""
import sys,os,numpy as np
from scipy.signal import butter,sosfiltfilt
from data import load_record,WEIGHT
from loop import velocity_ratio
RECORDS=('CNP100','LAC100','SP100','ICA50','ICA100','ICA140');M=WEIGHT.sum()/9.81;dt=.01
K0,FY,RATIO,EXPONENT=5683.7,44.542,.099222,.15745          # one isolator: kN/m, kN
UY=FY/K0;QY=(1-RATIO)*FY
dz=lambda z,v:(1-abs(z)**EXPONENT*(.5+.5*np.sign(v*z)))/UY    # dz/du
force=lambda u,z:4*(QY*z+RATIO*K0*u)
tangent=lambda z,v:4*(QY*dz(z,v)+RATIO*K0)
nrmse=lambda p,t:np.sqrt(((p-t)**2).mean()/t.var())
def slope(q,u,fc=5):
    s=butter(2,fc,fs=100,output='sos');d=np.gradient(sosfiltfilt(s,u),dt);return np.gradient(sosfiltfilt(s,q),dt)/np.where(abs(d)<1e-9,1e-9,d)
def generate(c,n=8):
    ug,g=load_record(c)[2:];h=dt/n;a=np.interp(np.arange((len(ug)-1)*n+1)*h,np.arange(len(ug))*dt,ug);y=np.zeros(3);S=[]
    D=lambda y,p:np.array([y[1],-force(y[0],y[2])/M-p,dz(y[2],y[1])*y[1]])
    for i in range(len(a)):
        if i%n==0:F=force(y[0],y[2]);S.append([y[0],-F/M,tangent(y[2],y[1]),F])
        if i==len(a)-1:break
        m=(a[i]+a[i+1])/2;k1=D(y,a[i]);k2=D(y+h/2*k1,m);k3=D(y+h/2*k2,m);k4=D(y+h*k3,a[i+1]);y=y+h/6*(k1+2*k2+2*k3+k4)
    x,acc,kt,F=np.array(S).T;os.makedirs('runs',exist_ok=True);np.savez(f'runs/sint_{c}s.npz',d=x[None],a=acc[None],kt=kt,Fi=F,f=(np.sqrt(kt/M)/2/np.pi)[None],u=ug,g=g)
def newmark(f,ug,xi=None,F=None):
    """Average acceleration. With F, the damping ratio is solved at each step to obtain this force."""
    x=v=a=0.;o=np.zeros((3,len(f)))
    for i in range(1,len(f)):
        w=2*np.pi*f[i];P=-ug[i]+4/dt**2*x+4/dt*v+a
        if F is not None:X=(P-F[i]/M)/(4/dt**2);V=2/dt*(X-x)-v;z=(F[i]/M-w*w*X)/(2*w*V) if V else 0.
        else:z=xi[i]
        c=2*w*z;X=(P+c*(2/dt*x+v))/(4/dt**2+2/dt*c+w*w);V=2/dt*(X-x)-v;a=-ug[i]-c*V-w*w*X;x,v=X,V;o[:,i]=x,a+ug[i],z
    return o
def best_damping(f,U,A,ug,n=1500):
    import jax,jax.numpy as J,optax
    f,U,A,ug=[J.asarray(q,J.float32) for q in(f,U,A,ug)];k=(2*J.pi*f)**2
    def sim(y):
        xi=.01+.39*jax.nn.sigmoid(y)
        def st(s,q):
            x,v,a=s;k,c,g=q;X=(-g+4/dt**2*x+4/dt*v+a+c*(2/dt*x+v))/(4/dt**2+2/dt*c+k);V=2/dt*(X-x)-v;a=-g-c*V-k*X;return(X,V,a),(X,a)
        X,a=jax.lax.scan(st,(J.zeros(()),)*3,(k,4*J.pi*f*xi,ug))[1];return X,a+ug,xi
    def L(y):X,a,_=sim(y);return((a-A)**2).mean()/A.var()+.2*((X-U)**2).mean()/U.var()
    op=optax.adam(optax.cosine_decay_schedule(.1,n,.02));y=J.zeros(len(f))
    def s(c,_):y,o=c;l,g=jax.value_and_grad(L)(y);u,o=op.update(g,o);return(optax.apply_updates(y,u),o),l
    (y,_),_=jax.jit(lambda c:jax.lax.scan(s,c,None,length=n))((y,op.init(y)));return np.array(sim(y),float)
def report(n,x,a,U,A,F):
    e=slope(F,U);h=(velocity_ratio(U)>=.6)&(e>0);print(f'{n:48s} slope {100*np.median(abs(slope(-M*a,x)[h]/e[h]-1)):5.1f}%  NRMSE a {nrmse(a,A):.3f} d {nrmse(x,U):.3f}')
if __name__=='__main__':
    task=sys.argv[1];sel=sys.argv[2:] or RECORDS
    for c in sel:
        if task=='generate':generate(c);print(c);continue
        R=np.load(f'runs/sint_{c}s.npz');U,A,F,f,ug=R['d'][0],R['a'][0],R['Fi'],R['f'][0],R['u']
        if task=='evaluate':
            for t in('','_constfxi'):
                for s in range(3):
                    p=f'runs/sint_{c}s_base_nm1_hd64_phifixed_cnn1_s{s}{t}.npz'
                    if not os.path.exists(p):continue
                    z=np.load(p);k=slice(100,100+z['f'].shape[1]);u=U[k];h=velocity_ratio(u)>=.6;fi=z['f'][0].astype(float)
                    report(f'{c} run {s} {t[1:]}',z['d'][0].astype(float),z['a'][0].astype(float),u,A[k],F[k]);print(f'    identified/tangent frequency: median {np.median(fi[h]):.3f}/{np.median(f[k][h]):.3f} Hz, difference of the squares {100*np.median(abs((fi[h]/f[k][h])**2-1)):.0f}%')
        else:
            o=newmark(f,ug,F=F);h=velocity_ratio(U)>.05;report(f'{c} tangent frequency, required damping',*o[:2],U,A,F);print(f'    outside 1-40%: {100*np.mean((o[2][h]<.01)|(o[2][h]>.4)):.0f}% of the time')
            report(f'{c} tangent frequency, best damping in 1-40%',*best_damping(f,U,A,ug)[:2],U,A,F)
