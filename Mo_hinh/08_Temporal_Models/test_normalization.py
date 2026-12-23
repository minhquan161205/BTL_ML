"""BatchNorm must use frozen train statistics during rolling inference."""
import io,unittest
import numpy as np
import torch
from normalization import CONFIGS,NormalizedLearner
import test_temporal as fixtures

class NormalizationChecks(unittest.TestCase):
 def test_frozen_batch_statistics_and_checkpoint(self):
  Fixture=fixtures.TemporalChecks
  Fixture.setUpClass()
  for name in ['TSMixer_BN_residual168_cov45','TSMixer_reference_direct168','TSMixer_reference_residual168_cov45']:
   with self.subTest(name=name):
    m=NormalizedLearner(CONFIGS[name],steps=2).fit(Fixture.training)
    a=m.predict(Fixture.full,700)[0][:40]
    b=m.predict(Fixture.short,700)[0]
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-4)
    np.testing.assert_array_equal(a,m.predict(Fixture.altered,700)[0][:40])
    saved=io.BytesIO();torch.save(m,saved);saved.seek(0)
    restored=torch.load(saved,weights_only=False,map_location='cpu')
    np.testing.assert_array_equal(a,restored.predict(Fixture.full,700)[0][:40])

if __name__=='__main__':unittest.main()
