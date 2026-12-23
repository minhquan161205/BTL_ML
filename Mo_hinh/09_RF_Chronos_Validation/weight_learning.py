"""A shared convex MAE coefficient; learned from specified calibration data only.

For d=C-R, |R+w*d-y|=|d|*|w-(y-R)/d| when d!=0.
The empirical L1 minimizer is a weighted median of roots, clipped to[0,1].
Service weights normalize MAE by each service's lag168 MAE and sample size.
This proves an empirical calibration optimum, never future optimality.
"""
import numpy as np
from ensemble import average

def objective(tables,w):
 values=[]
 for f in tables.values():
  baseline=np.mean(np.abs(f.y_true.to_numpy()-f.lag_168.to_numpy()))
  if baseline<=0:raise ValueError('Cannot normalize by zero baseline MAE')
  values.append(np.mean(np.abs(average(f.RF,f.Chronos,w)-f.y_true.to_numpy()))/baseline)
 return float(np.mean(values))

def fit_common_weight(tables):
 roots=[];weights=[]
 for f in tables.values():
  y=f.y_true.to_numpy(dtype=float);r=f.RF.to_numpy(dtype=float);c=f.Chronos.to_numpy(dtype=float)
  baseline=float(np.mean(np.abs(y-f.lag_168.to_numpy())))
  if not np.isfinite(baseline) or baseline<=0:raise ValueError('Invalid lag168 calibration baseline')
  d=c-r;mask=d!=0
  roots.extend(((y[mask]-r[mask])/d[mask]).tolist())
  weights.extend((np.abs(d[mask])/(len(y)*baseline)).tolist())
 if not roots:return .5
 roots=np.asarray(roots);weights=np.asarray(weights)
 order=np.argsort(roots);index=np.searchsorted(np.cumsum(weights[order]),weights.sum()/2,side='left')
 w=float(np.clip(roots[order[min(index,len(order)-1)]],0,1))
 if objective(tables,w)>objective(tables,.5)+1e-12:raise AssertionError('Calibration objective is not minimized')
 return w
