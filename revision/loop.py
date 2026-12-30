"""Isolation loop and its slope dQ/du.
reconstruct: in blocks of w samples with 50 % overlap, the mode shapes and the initial conditions are fitted by least squares to the
measured accelerations only; the displacement follows from the same model. velocity_ratio: |v| over the peak of each half cycle.
"""
import numpy as np
from scipy.signal import butter,sosfiltfilt
from data import WEIGHT,nrmse
g=lambda q:np.gradient(q,.01);M=WEIGHT/9.81
def nm(f,x,p,x0,v0):
    k=(2*np.pi*f)**2;c=4*np.pi*f*x;n=len(p);X,V=x0,v0;A=p[0]-c[0]*V-k[0]*X;O=np.zeros((2,n));O[:,0]=X,A;h=.01
    for i in range(1,n):
        q=(p[i]+4/h**2*X+4/h*V+A+c[i]*(2/h*X+V))/(4/h**2+2/h*c[i]+k[i]);V=2/h*(q-X)-V;X=q;A=p[i]-c[i]*V-k[i]*X;O[:,i]=X,A
    return O
def reconstruct(F,a,u,w=360):
    N=len(u);Aa=np.zeros_like(a);Dd=np.zeros_like(a);W=np.zeros(N);t0=np.zeros(w)
    for s in list(range(0,N-w,w//2))+[N-w]:
        k=slice(s,s+w);B=[]
        for m in(0,1):
            f,x=np.clip(F[2*m,k],.1,8),np.clip(F[2*m+1,k],.005,.6);B+=[nm(f,x,-u[k],0,0),nm(f,x,t0,1.,0),nm(f,x,t0,0,2*np.pi*f[0])]
        B=np.array(B);esc=B[:,1].std(1);C=np.linalg.lstsq((B[:,1]/esc[:,None]).T,(a[:,k]-u[k]).T,rcond=1e-6)[0].T/esc;q=np.hanning(w+2)[1:-1]+1e-6
        Aa[:,k]+=q*(C@B[:,1]+u[k]);Dd[:,k]+=q*(C@B[:,0]);W[k]+=q
    return Aa/W,Dd/W
def velocity_ratio(v):
    V=g(v);e=np.cumsum(V**2);e/=e[-1];z=np.where(np.diff(np.sign(V))!=0)[0];H=np.full(len(v),-1.)
    for i,j in zip(z[:-1],z[1:]):
        p=abs(V[i:j]).max()
        if 40<j-i<300 and p>.15*abs(V).max() and .05<e[i]<.95:H[i:j]=abs(V[i:j])/p
    H[:100]=-1;return H
_s=butter(2,5,fs=100,output='sos')
_f=lambda x:sosfiltfilt(_s,np.where(np.isfinite(x),x,0))
slope=lambda q,v:g(_f(q))/np.where(abs(g(_f(v)))<1e-9,1e-9,g(_f(v)))
