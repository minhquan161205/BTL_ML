import unittest
import numpy as np
import pandas as pd
from weight_learning import fit_common_weight,objective

class WeightChecks(unittest.TestCase):
 def test_matches_dense_grid_convex_minimum(self):
  rng=np.random.default_rng(59);tables={}
  for s,n in [('yellow',137),('green',73)]:
   y=rng.poisson(10,n).astype(float)
   tables[s]=pd.DataFrame(dict(y_true=y,RF=np.maximum(y+rng.normal(0,4,n),0),Chronos=np.maximum(y+rng.normal(1,6,n),0),lag_168=y+3))
  w=fit_common_weight(tables);grid=np.linspace(0,1,1001)
  self.assertLessEqual(objective(tables,w),min(objective(tables,float(v)) for v in grid)+1e-12)
 def test_identical_models_have_no_identifiable_weight(self):
  f=pd.DataFrame(dict(y_true=[1.,4.],RF=[2.,3.],Chronos=[2.,3.],lag_168=[4.,1.]))
  self.assertEqual(fit_common_weight({'a':f}),.5)
 def test_boundary_solution(self):
  f=pd.DataFrame(dict(y_true=[1.,2.],RF=[10.,11.],Chronos=[1.,2.],lag_168=[2.,3.]))
  self.assertEqual(fit_common_weight({'a':f}),1.)
 def test_common_weight_scales_services_equally(self):
  f=pd.DataFrame(dict(y_true=[1.,4.,2.],RF=[0.,3.,4.],Chronos=[2.,4.,1.],lag_168=[4.,1.,5.]))
  scaled=f*100
  self.assertEqual(fit_common_weight({'a':f}),fit_common_weight({'a':f,'b':scaled}))

if __name__=='__main__':unittest.main()
