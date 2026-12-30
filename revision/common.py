"""Shared by all methods: record, choice of the two physical modes, interpolation in time, two POD coordinates for the ARX models, and modal response with given f(t) and xi(t).
Set the record as the first command-line argument.
"""
import sfdd
import numpy as np,sys
from scipy.stats import spearmanr
from data import load_record,WEIGHT,nrmse
c=sys.argv[1];a,d,u,_=load_record(c);N=len(u);t=np.arange(N);dt=.01;g=lambda q:np.gradient(q,dt)
LIM=[(.2,.9),(1.2,4.5)]
def pick_modes(f,x,ph):
    r=[]
    for lo,hi in LIM:
        k=[j for j in range(len(f)) if lo<f[j]<hi and .005<x[j]<.6];k=max(k,key=lambda j:abs(ph[:,j]).sum()/(x[j]+.02)) if k else None
        r+=[np.nan]*2 if k is None else [f[k],x[k]]
    return r
def interp(T,F):
    F=np.array(F,float);out=[]
    for k in range(4):
        m=np.isfinite(F[:,k]);out.append(np.interp(t,np.array(T)[m],F[m,k]) if m.any() else np.full(N,[.45,.15,2.5,.05][k]))
    return np.array(out)
P=np.linalg.svd(a,full_matrices=False)[0][:,:2];z=P.T@a;z=z/z.std(1,keepdims=True)
R=np.vstack([z[:,1:-1],z[:,:-2],u[2:],u[1:-1],u[:-2]]);Z=z[:,2:]
def poles(th):
    A=np.zeros((4,4));A[:2]=th[:2,:4];A[2:,:2]=np.eye(2);l,V=np.linalg.eig(A);s=np.log(l.astype(complex))/dt;k=[i for i in range(4) if s[i].imag>0];return abs(s[k])/2/np.pi,-s.real[k]/abs(s[k]),V[:2,k]
def newmark(f,x):
    k=(2*np.pi*f)**2;cc=4*np.pi*f*x;X=V=0.;A=-u[0];O=np.zeros((2,N))
    for i in range(1,N):
        q=(-u[i]+4/dt**2*X+4/dt*V+A+cc[i]*(2/dt*X+V))/(4/dt**2+2/dt*cc[i]+k[i]);V=2/dt*(q-X)-V;X=q;A=-u[i]-cc[i]*V-k[i]*X;O[:,i]=X,A
    return O
def modal_response(F):
    O=[newmark(np.clip(F[2*m],.1,8),np.clip(F[2*m+1],.005,.6)) for m in(0,1)];Y=np.array([o[0] for o in O]);A=np.array([o[1] for o in O]);sd,sa=d.std(1).mean(),(a-u).std(1).mean()
    X=np.hstack([Y/sd,A/sa]);Ph=np.linalg.lstsq(X.T,np.hstack([d/sd,(a-u)/sa]).T,rcond=None)[0].T;return nrmse(Ph@A+u,a).mean(),nrmse(Ph@Y,d).mean()
