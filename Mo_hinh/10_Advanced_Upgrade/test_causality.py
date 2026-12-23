"""Meaningful invariance checks for the new feature and target contracts."""
import unittest,copy
from common import *

class CausalityTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.panels={s:Panel(s) for s in ['yellow','green']}
 def test_horizon_boundaries(self):
  for p in self.panels.values():
   for part,month in [('validation',5),('test',6)]:
    t=p.origins(part,6)
    self.assertTrue((p.hours[t].month==month).all());self.assertTrue((p.hours[t+5].month==month).all())
    self.assertEqual(len(t)*10,7390 if month==5 else 7150)
 def test_features_ignore_unobserved_future(self):
  for p0 in self.panels.values():
   p=copy.deepcopy(p0).graph(p0.train_end);t=np.array([p.may_end+24])
   x,b=p.features(t,True,6)
   changed=copy.deepcopy(p);changed.y[t[0]:]+=100000;changed.all[t[0]:]+=100000
   xx,bb=changed.features(t,True,6)
   np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(b,bb)
   self.assertFalse(np.array_equal(p.labels(t),changed.labels(t)))
 def test_graph_ignores_validation_and_test_counts(self):
  for p0 in self.panels.values():
   p=copy.deepcopy(p0).graph(p0.train_end);changed=copy.deepcopy(p0)
   changed.all[p.train_end:]*=100;changed.y[p.train_end:]*=100;changed.graph(p.train_end)
   np.testing.assert_array_equal(p.adjacency,changed.adjacency);np.testing.assert_array_equal(p.neighbors,changed.neighbors)
 def test_seasonal_baseline_alignment(self):
  for p in self.panels.values():
   t=p.origins('test',6)[::61];_,b=p.features(t,False,6,True)
   for h in range(6):np.testing.assert_array_equal(b[:,:,h],p.y[t+h-168])
 def test_interval_radius_cannot_see_current_or_future_error(self):
  from run_intervals import past_radius
  e=np.arange(500,dtype=float)%19;changed=e.copy();changed[400:]+=10000
  a=past_radius(e,.9,168);b=past_radius(changed,.9,168)
  np.testing.assert_array_equal(a[:401],b[:401]);self.assertNotEqual(a[-1],b[-1])
 def test_meta_recent_errors_use_only_finished_hours(self):
  from run_stacking import past_errors
  zones=pd.Series(np.tile([7,41],250));errors=pd.Series(np.arange(500)%13,dtype=float)
  changed=errors.copy();changed.iloc[400:]+=100000
  a=past_errors(errors,zones);b=past_errors(changed,zones)
  for key in a:np.testing.assert_array_equal(a[key].iloc[:402],b[key].iloc[:402])

if __name__=='__main__':unittest.main(verbosity=2)
