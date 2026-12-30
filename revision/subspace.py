"""Deterministic-stochastic subspace identification (DSI, N4SID with oblique projection) and modal parameters of a discrete state matrix.
"""
import numpy as np
from numpy.linalg import svd,pinv,lstsq,eig,qr
def han(y,r,c,o=0): return np.vstack([y[:,o+i:o+i+c] for i in range(r)])
def modal(Ad,C,dt=.01):
    l,V=eig(Ad);s=np.log(l.astype(complex))/dt;w=abs(s);k=[i for i in np.argsort(w) if s[i].imag>0]
    return w[k]/2/np.pi,-s.real[k]/w[k],(C@V)[:,k]
def dsi_svd(u,y,i):
    l,N=y.shape;j=N-2*i+1;U=han(u[None],2*i,j);Y=han(y,2*i,j);sc=np.sqrt(j)
    Uf=U[i:];Wp=np.vstack([U[:i],Y[:i*l]]);Yf=Y[i*l:]
    L=qr(np.vstack([Uf,Wp,Yf]).T/sc,mode='r').T;a,b=i,i+i*(l+1)
    R=L[b:,:b]@pinv(L[:b,:b],rcond=1e-9);O=R[:,a:]@L[a:b,:b]
    Q=L[:a,:b];O=O-O@pinv(Q)@Q
    X,S,_=svd(O,full_matrices=False);return X,S,l
def dsi_n(q,n):
    X,S,l=q;G=X[:,:n]*np.sqrt(S[:n]);C=G[:l];Ad=pinv(G[:-l])@G[l:]
    e,V=eig(Ad);m=abs(e);e=np.where(m>.9999,e/m*.9999,e);Ad=(V@np.diag(e)@np.linalg.inv(V)).real
    return Ad,C
