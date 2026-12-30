"""Sensitivity analysis (Table 1 of the article).
python table1.py run [N]   runs the missing cases, N at the same time (default 4). About 20 h of a desktop CPU core per seed.
python table1.py           prints the mean and standard deviation over the six records of the NRMSE of the measured levels.
Each configuration uses three runs (seeds 0, 1, and 2) per record."""
import os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from data import nrmse
RECORDS=['CNP100','LAC100','SP100','ICA50','ICA100','ICA140'];CLIP='--nm 3 --hd 128 --clip 1 --tag _clip1'
BASE='nm2_hd64_phismooth0.2_cnn1_s%d'
CASES=[('Baseline: 2 modes, hd = 64, mode-shape weight = 0.2','',BASE)]
CASES+=[(f'Displacement/acceleration weight ratio = {100*float(r):g}%',f'--rat {r}',BASE+f'_rat{float(r)}') for r in('0','0.05','0.1','0.15','0.4','0.8')]
CASES+=[('Initial conditions at the lower bound','--ic lb',BASE+'_iclb'),('Initial conditions at the upper bound','--ic ub',BASE+'_icub'),('Three measured levels','--sens 0,3,5',BASE+'_sens035')]
CASES+=[(f'Number of modes = {n}',f'--nm {n}',BASE.replace('nm2',f'nm{n}')) for n in(1,3)]+[(f'hd = {h}',f'--hd {h}',BASE.replace('hd64',f'hd{h}')) for h in(32,128)]
CASES+=[('Mode-shape weight = 0','--phi free','nm2_hd64_phifree_cnn1_s%d')]+[(f'Mode-shape weight = {w}',f'--lphi {w}',BASE.replace('0.2',f'{float(w)}')) for w in('0.02','2')]
CASES+=[(f'Window of {w} steps',f'--w {w}',BASE+f'_w{w}') for w in(50,200)]+[('Without CNN','--cnn 0',BASE.replace('cnn1','cnn0')),('3 modes, hd = 128, clipping of 1',CLIP,'nm3_hd128_phismooth0.2_cnn1_s%d_clip1')]
LIM=np.array([[.1,1.5],[1.5,4],[4,10]])
def at_limit(z):
    """True if a frequency stays within 1% of its limits for more than half of the strong motion (5 to 95% of the roof energy)."""
    e=np.cumsum(z['at'][0]**2);i,j=np.searchsorted(e/e[-1],[.05,.95]);f=z['f'][:,i:j];b=LIM[:len(f)];r=.01*(b[:,1:]-b[:,:1]);return bool((((f<b[:,:1]+r)|(f>b[:,1:]-r)).mean(1)>.5).any())
path=lambda c,n,s:f'runs/{c}_base_{n%s}.npz'
def run(k):
    c,o,s=k;subprocess.run([sys.executable,'modidl_jax.py','--record',c,'--seed',str(s),*o.split()],check=True,env=dict(os.environ,OMP_NUM_THREADS='1',XLA_FLAGS='--xla_cpu_multi_thread_eigen=false'))
if __name__=='__main__':
    if sys.argv[1:2]==['run']:
        J=[(c,o,s) for _,o,n in CASES for s in range(3) for c in RECORDS if not os.path.exists(path(c,n,s))]
        with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv)>2 else 4) as e:list(e.map(run,J))
    print(f"{'Configuration':52s} runs  at limit  acceleration   displacement")
    for l,o,n in CASES:
        k=[0,3,5] if 'sens' in n else slice(None);R=[]
        for c in RECORDS:
            z=[np.load(path(c,n,s)) for s in range(3) if os.path.exists(path(c,n,s))]
            if z:R.append((len(z),sum(map(at_limit,z)),*np.mean([(nrmse(q['a'],q['at'])[k].mean(),nrmse(q['d'],q['dt'])[k].mean()) for q in z],0)))
        if len(R)==6:R=np.array(R);m,d=R.mean(0),R.std(0,ddof=1);print(f'{l:52s} {int(R[:,0].sum()):4d}  {int(R[:,1].sum()):8d}  {m[2]:.3f} ({d[2]:.3f})  {m[3]:.3f} ({d[3]:.3f})')
        else:print(f'{l:52s} missing runs')
