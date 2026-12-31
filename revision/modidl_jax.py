"""ModIDL in JAX: same architecture as the TensorFlow version, optimized implementation used for the revised results.
Baseline of the article: python modidl_jax.py --record ICA140        (two modes, hd = 64, mode-shape smoothness weight of 0.2)
--phi free removes the smoothness term of the mode shapes. --cnn 0 removes the CNN features.
Result in runs/*.npz: a, d (reconstructed), at, dt (measured), f, xi, phi, Y, Ydd (modal responses), ug. The first window is excluded.
"""
import argparse,time,os;os.makedirs('runs',exist_ok=True)
p=argparse.ArgumentParser()
p.add_argument('--record',default='CNP100');p.add_argument('--phi',default='smooth',choices=['free','smooth','fixed']);p.add_argument('--lphi',type=float,default=.2)
p.add_argument('--cnn',type=int,default=1);p.add_argument('--superstructure',type=int,default=0);p.add_argument('--nm',type=int,default=2)
p.add_argument('--hd',type=int,default=64);p.add_argument('--ep',type=int,default=3000);p.add_argument('--lr',type=float,default=1e-3)
p.add_argument('--seed',type=int,default=0);p.add_argument('--tag',default='')
p.add_argument('--sens',default='',help='measured channels, e.g. 0,3,5 (0 roof, 5 isolation level)');p.add_argument('--w',type=int,default=100)
p.add_argument('--ic',default='',help='lb|ub: f and xi start at the lower or upper bound');p.add_argument('--const',default='',help='f|xi|fxi constant within each window')
p.add_argument('--rat',type=float,default=.2,help='displacement/acceleration weight ratio')
p.add_argument('--clip',type=float,default=1.,help='global norm of the gradient clipping (500 in the first submission; some runs of LAC100 did not converge with it)')
p.add_argument('--ranges',type=float,default=1.,help='factor applied to the limits of the frequency ranges')
p.add_argument('--f0',default='',help='initial frequencies in Hz, e.g. 0.5,2.5')
p.add_argument('--nodes',type=int,default=0,help='replaces the networks by free nodal values every NODES samples, with linear interpolation')
A=p.parse_args()
import jax,jax.numpy as jnp,numpy as np,optax
from jax import lax
from data import load_record,nrmse,FS
W=A.w;acc,dis,ug,g=load_record(A.record,A.superstructure);_m=len(ug)//W*W;acc,dis,ug,g=acc[:,:_m],dis[:,:_m],ug[:_m],g[:_m]; nd=len(acc); nm=A.nm; hd=A.hd; dt=1/FS
B=np.array([[.1,1.5],[1.5,4.],[4.,10.]])[:nm] if not A.superstructure else np.array([[.8,4.],[4.,12.],[12.,25.]])[:nm]
F0=np.array([1.2,3.25,5.])[:nm] if not A.superstructure else B.mean(1); X0=np.array([.05,.025,.02])[:nm]
B=B*A.ranges
if A.f0:F0=np.array([float(q) for q in A.f0.split(',')])
SE=np.array([int(c) for c in A.sens.split(',')]) if A.sens else np.arange(nd)
if A.ic: F0=B[:,0 if A.ic=='lb' else 1];X0=np.full(nm,.01 if A.ic=='lb' else .4)
nw=len(ug)//W; ma,md,mg,mc=abs(acc[SE]).max(),abs(dis[SE]).max(),abs(ug).max(),abs(g).max()
g=g/mc*A.cnn; f32=lambda x:jnp.asarray(x,jnp.float32)
Ugw=f32(ug.reshape(nw,W)); Gw=f32(g.reshape(nw,W)); Aw=f32(acc.reshape(nd,nw,W).transpose(1,0,2)); Dw=f32(dis.reshape(nd,nw,W).transpose(1,0,2))
glo=jax.nn.initializers.glorot_uniform(); ort=jax.nn.initializers.orthogonal()
def network(k,ni,no):
    k=jax.random.split(k,8)
    return dict(P=glo(k[0],(ni,hd)),p=jnp.zeros(hd),K=glo(k[1],(ni,4*hd)),U=jnp.concatenate([ort(q,(hd,hd)) for q in k[2:6]],1),
      b=jnp.concatenate([jnp.zeros(hd),jnp.ones(hd),jnp.zeros(2*hd)]),g=jnp.ones(hd),be=jnp.zeros(hd),D=glo(k[6],(hd,hd)),d=jnp.zeros(hd),O=glo(k[7],(hd,no)),o=jnp.zeros(no))
def forward(q,x,s,key,dr):
    pre=x@q['K']+q['b']
    def st(s,z):
        h,c=s;i,f,cc,o=jnp.split(z+h@q['U'],4);c=jax.nn.sigmoid(f)*c+jax.nn.sigmoid(i)*jnp.tanh(cc);h=jax.nn.sigmoid(o)*jnp.tanh(c);return(h,c),h
    s,h=lax.scan(st,s,pre); r=h+x@q['P']+q['p']
    r=(r-r.mean(-1,keepdims=True))/jnp.sqrt(r.var(-1,keepdims=True)+1e-3)*q['g']+q['be']
    if key is not None: r=r*jax.random.bernoulli(key,1-dr,r.shape)/(1-dr)
    return jax.nn.relu(r@q['D']+q['d'])@q['O']+q['o'],s
def newmark(f,xi,pp,s):
    k=(2*jnp.pi*f)**2;c=4*jnp.pi*f*xi
    def st(s,q):
        x,v,a=s;ki,ci,pi=q
        X=(pi+4/dt**2*x+4/dt*v+a+ci*(2/dt*x+v))/(4/dt**2+2/dt*ci+ki);V=2/dt*(X-x)-v;Ac=pi-ci*V-ki*X;return(X,V,Ac),(X,V,Ac)
    return lax.scan(st,s,(k,c,pp))
standardize=lambda s:(s-s.mean())/(s.std()+1e-8)
nin=8;nic=4+4*nm
def init_params(k):
    k=jax.random.split(k,nm+1);q=dict(m=[network(k[i],nin,2) for i in range(nm)])
    if A.ic:
        for m in q['m']: m['o']=jnp.array([-1.5,-3.]) if A.ic=='lb' else jnp.array([1.5,3.])
    q['c']=network(k[-1],nic,nm*nd) if A.phi!='fixed' else (jnp.concatenate([jnp.full((1,nd),.8),jnp.full((nm-1,nd),.2/max(nm-1,1))]) if nm>1 else jnp.ones((1,nd)))
    if A.nodes:
        nk=nw*W//A.nodes+2;lo=lambda y:float(np.log(y/(1-y)));q=dict(n=jnp.stack([jnp.concatenate([jnp.full((1,nk),float(np.arctanh(2*(X0[m]-.01)/.39-1))),jnp.full((1,nk),lo((F0[m]-B[m,0])/(B[m,1]-B[m,0])))]) for m in range(nm)]),c=jnp.stack([jnp.full((nd,nk),lo((v+2)/4)) for v in([.8]+[.2/max(nm-1,1)]*(nm-1) if nm>1 else [1.])]))
    return q
def at_nodes(v,j):
    t=j*W+jnp.arange(W);k=t//A.nodes;z=(t%A.nodes)/A.nodes;return v[...,k]*(1-z)+v[...,k+1]*z
def init_state():
    z=(jnp.zeros(hd),jnp.zeros(hd))
    return dict(h=[z]*nm,hc=z,y=[(jnp.zeros(()),)*3]*nm,f=[jnp.full(W,v,jnp.float32) for v in F0],x=[jnp.full(W,v,jnp.float32) for v in X0],ph=jnp.zeros((nm,nd)),w=jnp.zeros(()))
def window(q,s,i,key):
    j=i+1;pp=-Ugw[j];ks=jax.random.split(key,nm+1) if key is not None else [None]*(nm+1)
    pre=[newmark(s['f'][m],s['x'][m],pp,s['y'][m])[1] for m in range(nm)]
    com=[Ugw[i]/mg,Gw[i],Ugw[j]/mg,Gw[j]];fs,xs,hs,ys,yy=[],[],[],[],[]
    for m in range(nm):
        X=jnp.stack(com+[pre[m][2]/ma,pre[m][0]/md,standardize(s['x'][m]),standardize(s['f'][m])],1)
        if A.nodes: r,h=at_nodes(q['n'][m],j).T,s['h'][m]
        else: r,h=forward(q['m'][m],X,s['h'][m],ks[m],.05)
        xi=(jnp.tanh(r[:,0])+1)/2*.39+.01;f=jax.nn.sigmoid(r[:,1])*(B[m,1]-B[m,0])+B[m,0]
        if 'f' in A.const: f=jnp.full(W,f.mean())
        if 'xi' in A.const: xi=jnp.full(W,xi.mean())
        sy,Y=newmark(f,xi,pp,s['y'][m]);fs.append(f);xs.append(xi);hs.append(h);ys.append(sy);yy.append(Y)
    hc=s['hc']
    if A.nodes and A.phi!='fixed': ph=jax.nn.sigmoid(at_nodes(q['c'],j))*4-2
    elif A.phi=='fixed': ph=jnp.repeat(q['c'][:,:,None],W,2)
    else:
        X=jnp.stack(com+[z for m in range(nm) for z in(pre[m][2]/ma,pre[m][0]/md,standardize(s['x'][m]),standardize(s['f'][m]))],1)
        r,hc=forward(q['c'],X,hc,ks[-1],.2 if A.phi=='free' else .0);ph=(jax.nn.sigmoid(r)*4-2).T.reshape(nm,nd,W)
    Yd=jnp.stack([y[0] for y in yy]);Ya=jnp.stack([y[2] for y in yy])
    a=jnp.einsum('mdk,mk->dk',ph,Ya)+Ugw[j];d=jnp.einsum('mdk,mk->dk',ph,Yd)
    La=((a-Aw[j])[SE]**2).mean()/(Aw[j][SE].var(1).mean()+1e-6);Ld=((d-Dw[j])[SE]**2).mean()/(Dw[j][SE].var(1).mean()+1e-6)
    sx=sum(jnp.maximum(abs(jnp.diff(x)/x[:-1])-.1,0).mean() for x in xs);sf=sum(jnp.maximum(abs(jnp.diff(f))-.1,0).mean() for f in fs)
    L=5*La+5*A.rat*Ld+sx+sf+10*((ph.sum(0)-1)**2).mean()
    if A.phi=='smooth':
        e=jnp.concatenate([jnp.where(s['w']>0,s['ph'],ph[:,:,0])[:,:,None],ph],2);L=L+A.lphi*((jnp.diff(e,axis=2)/dt)**2).mean()
    return L,(dict(h=hs,hc=hc,y=ys,f=fs,x=xs,ph=ph[:,:,-1],w=s['w']+1),(a,d,jnp.stack(fs),jnp.stack(xs),ph,Yd,Ya))
N=A.ep*(nw-1);opt=optax.chain(optax.clip_by_global_norm(A.clip),optax.adam(optax.cosine_decay_schedule(A.lr,N,.02)))
@jax.jit
def epoch(q,o,key):
    def st(c,i):
        q,o,s,key=c;key,k=jax.random.split(key);(L,(s,_)),G=jax.value_and_grad(window,has_aux=True)(q,s,i,k)
        G=jax.tree.map(jnp.nan_to_num,G);u,o=opt.update(G,o);return(optax.apply_updates(q,u),o,s,key),L
    (q,o,_,key),L=lax.scan(st,(q,o,init_state(),key),jnp.arange(nw-1));return q,o,key,L.sum()
@jax.jit
def infer(q):
    def st(s,i): L,(s,O)=window(q,s,i,None);return s,(L,O)
    _,(L,O)=lax.scan(st,init_state(),jnp.arange(nw-1));return L.sum(),O
key=jax.random.PRNGKey(A.seed);key,k=jax.random.split(key);q=init_params(k);o=opt.init(q);best=(1e30,q);H=[];t0=time.time()
nom=f"{A.record}_{'sup' if A.superstructure else 'base'}_nm{nm}_hd{hd}_phi{A.phi}{A.lphi if A.phi=='smooth' else ''}_cnn{A.cnn}_s{A.seed}{'_sens'+A.sens.replace(',','') if A.sens else ''}{f'_w{W}' if W!=100 else ''}{'_ic'+A.ic if A.ic else ''}{'_const'+A.const if A.const else ''}{f'_rat{A.rat}' if A.rat!=.2 else ''}{f'_nodes{A.nodes}' if A.nodes else ''}{A.tag}"
def join(x): x=np.asarray(x);return np.moveaxis(x,0,-2).reshape(*x.shape[1:-1],-1)
for e in range(A.ep):
    q,o,key,L=epoch(q,o,key);H.append(float(L))
    if e%25==24 or e==A.ep-1:
        Li,O=infer(q);Li=float(Li)
        if Li<best[0]:best=(Li,q)
        if e%250==249 or e==24:
            a,d=join(O[0]),join(O[1]);print(f'{nom} ep{e+1} L{Li:.3f} a {nrmse(a,acc[:,W:]).mean():.3f} d {nrmse(d,dis[:,W:]).mean():.3f} {time.time()-t0:.0f}s',flush=True)
O=[join(x) for x in infer(best[1])[1]];s=slice(W,None)
np.savez(f'runs/{nom}.npz',a=O[0],d=O[1],f=O[2],xi=O[3],phi=O[4],Y=O[5],Ydd=O[6],at=acc[:,s],dt=dis[:,s],ug=ug[s],H=H,t=time.time()-t0)
print('DONE',nom,'a',nrmse(O[0],acc[:,s]).round(3),'d',nrmse(O[1],dis[:,s]).round(3),f'{time.time()-t0:.0f}s')
