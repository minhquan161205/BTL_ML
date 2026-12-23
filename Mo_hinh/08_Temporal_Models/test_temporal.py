"""Focused correctness checks for the new temporal inference/training protocol."""
import io,unittest
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'07_Strong_Models')]
from temporal_models import *
from run_strong_benchmark import load
from scipy.stats import nbinom

class TemporalChecks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(2)
  X,y,k=load('green','train')
  cls.training=Panel(X.iloc[:7000],y.iloc[:7000],k.iloc[:7000])
  cls.full=Panel(X.iloc[:7200],y.iloc[:7200],k.iloc[:7200],cls.training.encoder)
  cls.short=Panel(X.iloc[:7040],y.iloc[:7040],k.iloc[:7040],cls.training.encoder)
  altered=y.iloc[:7200].copy();altered.iloc[7040:]=100000
  cls.altered=Panel(X.iloc[:7200],altered,k.iloc[:7200],cls.training.encoder)
 def test_negative_binomial_parameterization(self):
  mu=torch.tensor([.2,4.,200.],dtype=torch.float64);r=torch.tensor([.7,3.,80.],dtype=torch.float64)
  y=torch.tensor([0.,5.,180.],dtype=torch.float64)
  d=torch.distributions.NegativeBinomial(r,logits=mu.log()-r.log())
  np.testing.assert_allclose(d.mean.numpy(),mu.numpy(),rtol=1e-12)
  np.testing.assert_allclose(d.log_prob(y).numpy(),nbinom.logpmf(y.numpy(),r.numpy(),(r/(r+mu)).numpy()),rtol=1e-11)
 def test_prior_does_not_depend_on_later_rows(self):
  np.testing.assert_allclose(self.full.level[:self.short.n],self.short.level,rtol=1e-12)
 def test_rolling_and_checkpoint_invariance(self):
  for family in ['deepar','tsmixer','tft']:
   with self.subTest(family=family):
    m=Learner(dict(family=family,style='residual',context=48),steps=2).fit(self.training)
    a=m.predict(self.full,700,704)[0]
    b=m.predict(self.short,700)[0];c=m.predict(self.altered,700,704)[0]
    np.testing.assert_allclose(a,b,atol=1e-4,rtol=1e-5);np.testing.assert_array_equal(a,c)
    saved=io.BytesIO();torch.save(m,saved);saved.seek(0)
    restored=torch.load(saved,weights_only=False,map_location='cpu')
    np.testing.assert_array_equal(a,restored.predict(self.full,700,704)[0])
    self.assertTrue(np.isfinite(a).all());self.assertTrue((a>=0).all())
 def test_target_not_used_by_forward(self):
  for family in ['deepar','tsmixer','tft']:
   m=Learner(dict(family=family,style='direct',context=48),steps=1).fit(self.training)
   b=m.batch(m.arrays(self.full),np.array([700,701]),np.array([0,1]))
   m.model.eval()
   with torch.inference_mode():
    first=m.model(b);b['target']=torch.full_like(b['target'],100000.)
    if 'counts' in b:b['counts']=torch.full_like(b['counts'],100000.)
    second=m.model(b)
   first=first if isinstance(first,tuple) else (first,);second=second if isinstance(second,tuple) else (second,)
   for a,c in zip(first,second):torch.testing.assert_close(a,c,rtol=0,atol=0)
 def test_revision_covariates_and_checkpoints(self):
  from revisions import CONFIGS,RevisionLearner
  for name in ['DeepAR_scaled_residual48','TSMixer_residual168_cov45','TFT_residual48_cov45']:
   with self.subTest(name=name):
    m=RevisionLearner(CONFIGS[name],steps=2).fit(self.training)
    a=m.predict(self.full,700,704)[0];b=m.predict(self.short,700)[0]
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-4)
    np.testing.assert_array_equal(a,m.predict(self.altered,700,704)[0])
    saved=io.BytesIO();torch.save(m,saved);saved.seek(0)
    restored=torch.load(saved,weights_only=False,map_location='cpu')
    np.testing.assert_array_equal(a,restored.predict(self.full,700,704)[0])

if __name__=='__main__':unittest.main()
