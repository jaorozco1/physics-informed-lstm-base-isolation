"""STTF and wavelet FRF (two-mode fit of the transfer function), covariance-driven SSI (output only), segmented ARX, and TVARX with B-splines.
Each generator yields (sample, (f, xi, shape)).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import BSpline
h=.01;R12=np.sqrt(12)
FR=np.r_[np.arange(.2,1.2,.05),np.arange(1.2,5.6,.15)]
def frf(U,Y,x0s):
    """Relative response: Y = sum phi_m w^2 U/(wm^2-w^2+2i xi_m wm w). The shapes follow from linear least squares."""
    w=2*np.pi*FR;r=lambda z:np.concatenate([z.real,z.imag],-1);B=r(Y);esc=np.linalg.norm(B)+1e-30
    def G(p):
        wm=2*np.pi*p[:2];g=r(np.array([w**2*U/(wm[m]**2-w**2+2j*p[2+m]*wm[m]*w) for m in(0,1)]));ph=np.linalg.lstsq(g.T,B.T,rcond=1e-8)[0];return ((ph.T@g-B)/esc).ravel(),ph.T
    b=None
    for x0 in x0s:
        s=least_squares(lambda p:G(p)[0],x0,bounds=([.15,1.2,.003,.003],[1.3,4.6,.8,.5]),x_scale=[.2,1,.1,.05],max_nfev=25)
        if b is None or s.cost<b.cost:b=s
    p=b.x;return p[:2],p[2:],G(p)[1]
INI=([.45,2.6,.15,.06],[.8,3.2,.1,.05],[.3,2.2,.25,.05])
def sttf(u,yr,w,paso):
    N=len(u);k=np.arange(w)*h;E=np.exp(-2j*np.pi*FR[:,None]*k)*np.hanning(w)
    for s in range(0,N-w+1,paso):yield s+w/2,frf(E@u[s:s+w],(E@yr[:,s:s+w].T).T,INI)
def cwt(u,yr,w,paso):
    N=len(u);w0=w*h*2*np.pi*.4/R12;S=np.zeros((7,len(FR),N),complex);X=np.vstack([u,yr])
    for j,f in enumerate(FR):
        sg=w0/(2*np.pi*f);n=min(int(4*sg/h)+1,N//2-1);t=np.arange(-n,n+1)*h;psi=np.exp(-t**2/2/sg**2)*np.exp(2j*np.pi*f*t)/sg
        for i in range(7):S[i,j]=np.convolve(X[i],psi,'same')
    for s in range(w//2,N-w//2,paso):yield s,frf(S[0,:,s],S[1:,:,s],INI)
def ssi(yr,w,paso,n,i,modal):
    N=yr.shape[1];l=len(yr)
    for s in range(0,N-w+1,paso):
        y=yr[:,s:s+w];y=y-y.mean(1,keepdims=True);Rk=[y[:,k:]@y[:,:w-k].T/w for k in range(2*i)];T=np.block([[Rk[a+i-b] for b in range(i)] for a in range(i)])
        try:
            U,S,_=np.linalg.svd(T);O=U[:,:n]*np.sqrt(S[:n]);yield s+w/2,modal(np.linalg.lstsq(O[:-l],O[l:],rcond=None)[0],O[:l])
        except Exception:yield s+w/2,(np.array([]),)*3
def segmented_arx(R,Z,w,paso,poles):
    for s in range(0,R.shape[1]-w+1,paso):yield s+w/2+2,poles(np.linalg.lstsq(R[:,s:s+w].T,Z[:,s:s+w].T,rcond=1e-8)[0].T)
def tvarx_bspline(R,Z,w,paso,poles,su):
    n=R.shape[1];q=max(5,int(np.ceil(n/w))+3);kn=np.r_[[0]*3,np.linspace(0,n,q-2),[n]*3].astype(float);B=BSpline.design_matrix(np.arange(n)+.0,kn,3).toarray()
    X=(R/np.r_[np.ones(4),np.full(3,su)][:,None]);p=len(R);D=(X.T[:,:,None]*B[:,None,:]).reshape(n,-1)
    G=D.T@D;th=np.linalg.lstsq(G+1e-7*np.trace(G)/len(G)*np.eye(len(G)),D.T@Z.T,rcond=None)[0].reshape(p,B.shape[1],2)
    for k in range(0,n,paso):yield k+2,poles(np.einsum('pbm,b->mp',th,B[k]))
