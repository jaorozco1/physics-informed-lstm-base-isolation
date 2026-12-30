"""NRMSE and median error of the slope of the isolation loop for a result of modidl_jax.py.
Usage: python slope_error.py runs/RESULT.npz
"""
import sys,numpy as np
from loop import slope,velocity_ratio,WEIGHT,nrmse
z=np.load(sys.argv[1]);Q=lambda a:-(WEIGHT[:,None]/9.81*a).sum(0)
q0,u0,q,u=Q(z['at']),z['dt'][5].astype(float),Q(z['a']),z['d'][5].astype(float);H=velocity_ratio(u0);k0,k=slope(q0,u0),slope(q,u);e=abs(k/k0-1)
print('NRMSE acceleration %.3f, displacement %.3f'%(nrmse(z['a'],z['at']).mean(),nrmse(z['d'],z['dt']).mean()))
print('Median slope error: high velocity %.3f, intermediate velocity %.3f'%(np.median(e[(H>=.6)&(k0>0)]),np.median(e[(H>=.25)&(H<.6)&(k0>0)])))
