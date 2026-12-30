"""Applies one family of methods with several window or memory lengths and measures the slope of the isolation loop.
Usage: python sweep_methods.py RECORD FAMILY
FAMILY: DSI, OKID, STSFDD, RSI, ARX (RARX and TVARX-MLS), SEG (segmented ARX and TVARX with B-splines), STTF, CWT, SSI
Adding a length in samples to DSI, OKID, STSFDD, STTF, CWT, or SSI runs only that window, e.g., DSI360.
For each length only the best variant (model order, frequency limit between modes) is kept, which favors these methods.
Output: runs/bar_RECORD_FAMILY.json; field b = [NRMSE of Q, NRMSE of u, median slope error at high velocity, idem at intermediate velocity, rank correlation].
"""
import os;os.makedirs('runs',exist_ok=True)
import sys,json
record,fam=sys.argv[1:3];sys.argv=['x',record]
import common as m,numpy as np,os
from loop import reconstruct,slope,velocity_ratio,WEIGHT,nrmse
from subspace import dsi_svd,dsi_n,modal
import subspace
from okid import okid_era as okid
a,d,u,N=m.a,m.d,m.u,m.N;M=WEIGHT/9.81;q0,v0=-(M[:,None]*a).sum(0),d[5];H=velocity_ratio(v0);k0=slope(q0,v0);za=(H>=.6)&(k0>0);zm=(H>=.25)&(H<.6)&(k0>0)
def pols(gen,n):
    P=[(t,)+tuple(x) for t,x in gen];o=[]
    for lim in(.9,1.3):
        m.LIM[:]=[(.15,lim),(max(lim,1.2),4.5)];T,F=[],[]
        for t,f,x,p in P:T.append(t);F.append(m.pick_modes(f,x,p) if len(f) else [np.nan]*4)
        ok=np.isfinite(np.array(F)[:,0]).mean();o.append((ok,m.interp(T,F)))
    return o
empty=(np.array([]),)*3
def sliding(fn,w,paso=5,a=a):
    for s in range(0,N-w+1,paso):
        try:yield s+w/2,modal(*fn(u[s:s+w],a[:,s:s+w]))
        except Exception:yield s+w/2,empty
def g_rsi(lam,i,n,paso=5):
    L=int(4/(1-lam));h0=subspace.han
    for e in range(200,N,paso):
        s=max(0,e-L);j=e-s-2*i+1;w=lam**(np.arange(j)[::-1]/2);subspace.han=lambda y,r,cc,o=0:h0(y,r,cc,o)*w
        try:x=modal(*dsi_n(dsi_svd(u[s:e],a[:,s:e],i),n))
        except Exception:x=empty
        subspace.han=h0;yield e-.5/(1-lam),x
def g_rarx(lam):
    R,Z=m.R,m.Z;p=len(R);Pm=np.eye(p)*1e4;th=np.zeros((2,p))
    for k in range(R.shape[1]):
        r=R[:,k];K=Pm@r/(lam+r@Pm@r);th=th+np.outer(Z[:,k]-th@r,K);Pm=(Pm-np.outer(K,r@Pm))/lam;Pm=(Pm+Pm.T)/2
        if np.trace(Pm)>1e8:Pm*=1e8/np.trace(Pm)
        if k>150 and k%5==0:yield k+2-.5/(1-lam),m.poles(th)
def g_tvarx(h):
    R,Z=m.R,m.Z;n=R.shape[1];sc=np.r_[np.ones(4),np.full(3,u.std())];mm=np.arange(n)
    for k in range(0,n,5):
        s=slice(max(0,k-3*h),min(n,k+3*h+1));tau=(mm[s]-k)/h;w=np.exp(-tau**2/4);X=R[:,s]/sc[:,None];X=np.vstack([X,X*tau])*w
        yield k+2,m.poles(np.linalg.lstsq(X.T,(Z[:,s]*w).T,rcond=1e-8)[0].T[:,:7])
def g_st(w):
    fr=np.arange(0,6.3,.02)
    for s in range(0,N-w+1,10):
        r=m.sfdd._st_window((a[:,s:s+w].T,u[s:s+w,None],100,max(4,min(40,w//6)),fr,.2,6,(.05,.2),1.5,.01,.35,.1));t=(s+w/2)/100
        yield t*100,(empty if r is None else (r['f'],r['xi'],r['phi']*abs(r['Gamma'][:,0])))
W=(50,100,150,200,300,360,500);C=[]
if fam=='DSI':
    for w in W:
        for n in(4,6):
            i=max(2,min(23,w//16))
            if i*7>=n+7: C.append((w,'DSI',lambda w=w,n=n,i=i:sliding(lambda x,y:dsi_n(dsi_svd(x,y,i),n),w)))
if fam[:4]=='OKID':
    zz=m.P.T@a;zz=zz/zz.std(1,keepdims=True);C=[(w,'OKID-ERA',lambda w=w,p=p:sliding(lambda x,y,p=p:okid(x,y,4,p,100),w,5,zz)) for w in ([int(fam[4:])] if fam[4:] else W[1:]) for p in(5,10,20) if 3*p+1<.6*w]
if fam[:6]=='STSFDD': C=[(w,'STSFDD',lambda w=w:g_st(w)) for w in ([int(fam[6:])] if fam[6:] else W[1:])]
if fam[:3]=='DSI' and fam[3:]: C=[(w,'DSI',lambda w=w,n=n,i=max(2,min(23,w//16)):sliding(lambda x,y:dsi_n(dsi_svd(x,y,i),n),w)) for w in [int(fam[3:])] for n in(4,6) if max(2,min(23,w//16))*7>=n+7]
if fam=='RSI': C=[(round(1/(1-l)),'RSI',lambda l=l,i=i:g_rsi(l,i,n=4 if l<.98 else 6)) for l,i in((.95,4),(.97,6),(.98,10),(.99,16),(.995,20))]
if fam=='ARX': C=[(round(1/(1-l)),'RARX',lambda l=l:g_rarx(l)) for l in(.9,.95,.97,.98,.99,.995)]+[(2*h,'TVARX',lambda h=h:g_tvarx(h)) for h in(10,25,50,75,100,180)]
import frequency_domain as tf
yr=a-u;W2=(100,150,200,300,360,500,900);amp=lambda g:((t,(f,x,p)) for t,(f,x,p) in g)
if fam[:4]=='STTF': C=[(w,'STTF',lambda w=w:tf.sttf(u,yr,w,10)) for w in ([int(fam[4:])] if fam[4:] else W2)]
if fam[:3]=='CWT': C=[(w,'Wavelet',lambda w=w:tf.cwt(u,yr,w,10)) for w in ([int(fam[3:])] if fam[3:] else W2)]
if fam[:3]=='SSI': C=[(w,'SSI',lambda w=w,n=n,yy=yy:tf.ssi(yy,w,10,n,min(20,w//10),modal)) for w in ([int(fam[3:])] if fam[3:] else W2) for n in(4,6) for yy in(yr,a)]
if fam=='SEG': C=[(w,'Segmented ARX',lambda w=w:tf.segmented_arx(m.R,m.Z,w,5,m.poles)) for w in W2]+[(w,'TVARX-Bspline',lambda w=w:tvb(w)) for w in(50,100,200,360,500)]
tvb=lambda w:tf.tvarx_bspline(m.R,m.Z,w,5,m.poles,u.std())
out={}
def measure(q,v):
    k=slope(q,v);s=slice(100,None);return [float(x) for x in(nrmse(q[s],q0[s]),nrmse(v[s],v0[s]),np.median(abs(k[za]/k0[za]-1)),np.median(abs(k[zm]/k0[zm]-1)),m.spearmanr(k[za],k0[za])[0])]
for w,n,L_ in ((w,n,pols(gen(),n)) for w,n,gen in C):
    for ok,F in L_:
        ra=m.modal_response(F);r=[]
        for wb in sorted({360,max(100,w)},reverse=True) if w!=360 else [360]:
            A,D=reconstruct(F,a,u,wb);r.append(measure(-(M[:,None]*A).sum(0),D[5]))
        b=r[[x for x in(sorted({360,max(100,w)},reverse=True) if w!=360 else [360])].index(360)];o=r[0] if len(r)==1 else r[1-r.index(b)]
        L=dict(ok=float(ok),a=float(ra[0]),d=float(ra[1]),b=b,o=o);key=f'{n}|{w}'
        if key not in out or L['b'][2]<out[key]['b'][2]:out[key]=L;np.savez(f'runs/bar_{record}_{n}_{w}.npz',F=F)
for k,L in out.items():print(record,k,f"ok {L['ok']:.2f} a {L['a']:.2f} d {L['d']:.2f} | 3.6s: Q {L['b'][0]:.2f} high-v {L['b'][2]:.2f} mid-v {L['b'][3]:.2f} | own block: Q {L['o'][0]:.2f} high-v {L['o'][2]:.2f} mid-v {L['o'][3]:.2f}")
json.dump(out,open(f'runs/bar_{record}_{fam}.json','w'))
