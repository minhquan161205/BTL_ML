"""Mathematical and application-contract tests; no synthetic accuracy claims."""
import unittest
import numpy as np
import pandas as pd
from ensemble import average,identities,validate_history,features_from_history,TZ

class EnsembleChecks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.origin=pd.Timestamp('2023-05-01',tz=TZ);cls.anchor=pd.Timestamp('2023-01-01',tz=TZ)
  cls.hours=pd.date_range(cls.anchor,cls.origin,inclusive='left',freq='h')
  cls.zones=np.arange(1,11);cls.values=(np.arange(len(cls.hours)*10)%37).reshape(-1,10)
  cls.frame=pd.DataFrame(dict(target_hour=np.repeat(cls.hours,10),zone_id=np.tile(cls.zones,len(cls.hours)),pickup_count=cls.values.ravel()))
 def test_exact_average_and_convex_bounds(self):
  r=np.array([0.,1.,100.]);c=np.array([2.,1.,120.]);p=average(r,c)
  np.testing.assert_array_equal(p,(r+c)/2)
  self.assertTrue(((p>=np.minimum(r,c))&(p<=np.maximum(r,c))).all())
  np.testing.assert_array_equal(average(r,c,0),r);np.testing.assert_array_equal(average(r,c,1),c)
 def test_mse_and_mae_identities(self):
  rng=np.random.default_rng(17)
  for n in [3,100,10000]:
   y=rng.poisson(10,n);r=np.maximum(y+rng.normal(0,4,n),0);c=np.maximum(y+rng.normal(1,6,n),0)
   d=identities(y,r,c)
   self.assertLessEqual(d['ensemble_MAE'],(d['RF_MAE']+d['Chronos_MAE'])/2+1e-12)
   self.assertLessEqual(d['ensemble_MSE'],(d['RF_MSE']+d['Chronos_MSE'])/2+1e-12)
 def test_counterexample_no_guarantee_of_beating_both(self):
  y=np.array([10.,20.]);r=np.array([0.,5.]);c=y.copy()
  self.assertGreater(np.abs(average(r,c)-y).mean(),np.abs(c-y).mean())
  np.testing.assert_array_equal(average(np.array([5.,15.]),np.array([15.,25.])),y)
 def test_bad_vectors_rejected(self):
  for r,c,w in [([1],[1,2],.5),([np.nan],[1],.5),([-1],[1],.5),([1],[1],1.1),([[1]],[[1]],.5)]:
   with self.assertRaises(ValueError):average(r,c,w)
 def test_exact_features_without_current_label(self):
  values,hours,origin=validate_history(self.frame,self.origin,self.zones,self.anchor)
  X=features_from_history(values,hours,self.zones,origin,origin)
  for lag in [1,2,24,168]:np.testing.assert_array_equal(X[f'lag_{lag}'],self.values[-lag])
  np.testing.assert_array_equal(X.rolling_mean_24,self.values[-24:].mean(0))
  self.assertNotIn('pickup_count',X);self.assertEqual(len(X),10)
 def test_future_current_and_missing_hours_rejected(self):
  for bad in [self.frame.iloc[10:],self.frame.iloc[:-10],self.frame.iloc[:-1],pd.concat([self.frame,self.frame.iloc[:1]])]:
   with self.assertRaises(ValueError):validate_history(bad,self.origin,self.zones,self.anchor)
  future=self.frame.iloc[-10:].copy();future.target_hour=self.origin
  with self.assertRaises(ValueError):validate_history(pd.concat([self.frame,future]),self.origin,self.zones,self.anchor)
 def test_wrong_zones_counts_and_timezone_rejected(self):
  for col,value in [('zone_id',999),('pickup_count',-.1),('pickup_count',.5),('pickup_count',np.nan)]:
   bad=self.frame.copy();bad[col]=bad[col].astype(float);bad.loc[0,col]=value
   with self.assertRaises(ValueError):validate_history(bad,self.origin,self.zones,self.anchor)
  with self.assertRaises(ValueError):validate_history(self.frame,self.origin.tz_localize(None),self.zones,self.anchor)
 def test_elapsed_time_across_spring_dst(self):
  self.assertEqual(len(pd.date_range('2023-03-12','2023-03-13',inclusive='left',freq='h',tz=TZ)),23)
  values,hours,origin=validate_history(self.frame,self.origin,self.zones,self.anchor)
  self.assertEqual(len(values),len(self.hours));self.assertEqual(hours[-1],origin-pd.Timedelta(hours=1))

if __name__=='__main__':unittest.main()
