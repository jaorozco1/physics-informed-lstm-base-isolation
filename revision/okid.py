"""OKID-ERA (Juang et al. 1993).
"""
import numpy as np
from numpy.linalg import svd,lstsq
def okid_era(u,y,n,p,h=60):
    """Observer Markov parameters of order p and Hankel matrix of h x (h-1) blocks."""
    l,N=y.shape;V=np.vstack([u[p:]]+[z for k in range(1,p+1) for z in(u[p-k:N-k],*y[:,p-k:N-k])]);Yb=lstsq(V.T,y[:,p:].T,rcond=1e-8)[0].T
    D=Yb[:,0];b1=[Yb[:,1+k*(l+1)] for k in range(p)];b2=[Yb[:,2+k*(l+1):2+k*(l+1)+l] for k in range(p)];M=[]
    for k in range(2*h):
        z=(b1[k]+b2[k]@D) if k<p else np.zeros(l)
        for q in range(min(k,p)): z=z+b2[q]@M[k-q-1]
        M.append(z)
    M=np.array(M);i=np.arange(h)[:,None]+np.arange(h-1)[None];H0=M[i].transpose(0,2,1).reshape(h*l,-1);H1=M[i+1].transpose(0,2,1).reshape(h*l,-1)
    X,S,Vt=svd(H0,full_matrices=False);X,S,Vt=X[:,:n],S[:n],Vt[:n];q=1/np.sqrt(S);return (q[:,None]*(X.T@H1@Vt.T))*q,(X*np.sqrt(S))[:l]
