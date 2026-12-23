"""Regression tests for request isolation and timezone-equivalent calibration."""
import unittest
from unittest.mock import patch
from common import *
from forecaster import MultiHorizonForecaster,TaxiForecastSystem

class RequestContractTests(unittest.TestCase):
 def test_missing_raw_observation_is_not_imputed_as_zero(self):
  raw=pd.read_parquet(ROOT/'Chuan_bi_chung/02_Lam_sach_du_lieu/Ket_qua/green_hourly.parquet')
  raw.loc[0,'pickup_count']=pd.NA
  with patch('common.pd.read_parquet',return_value=raw):
   with self.assertRaisesRegex(ValueError,'missing observations'):Panel('green')
 def test_repeated_requests_do_not_erase_auxiliary_history(self):
  # Use the real causal feature path with a lightweight deterministic head.
  p=Panel('green').graph(Panel('green').train_end);t=p.may_end
  instance=MultiHorizonForecaster.__new__(MultiHorizonForecaster)
  instance.panel=p;instance.service='green';instance.name='TCN_fixed_graph';instance.model=object()
  original=p.all.copy();original_y=p.y.copy()
  def head(model,panel,times):
   np.testing.assert_array_equal(panel.all[times[0]:],0)
   # Must retain auxiliary counts before the later request's origin.
   np.testing.assert_array_equal(panel.all[:times[0]],original[:times[0]])
   return np.ones((1,10,6)),None,None
  with patch('forecaster.model_predict',side_effect=head):
   for origin in [t,t+24,t]:
    history=p.keys(np.arange(origin));history['pickup_count']=original_y[:origin].ravel()
    self.assertEqual(len(instance.forecast(history,p.hours[origin])),60)
  np.testing.assert_array_equal(instance.panel.all,original);np.testing.assert_array_equal(instance.panel.y,original_y)
 def test_utc_and_new_york_origin_use_same_month_ledger(self):
  p=Panel('green');t=p.hours.get_indexer([pd.Timestamp('2023-05-31 22:00',tz='America/New_York')])[0]
  history=p.keys(np.arange(t));history['pickup_count']=p.y[:t].ravel()
  class FakeMulti:
   def forecast(self,history,origin):
    return pd.DataFrame([dict(horizon=h,zone_id=z,y_pred=2.) for h in range(1,7) for z in p.zones])
  class FakeOne:
   def forecast(self,history,origin):return pd.DataFrame(dict(zone_id=p.zones,y_pred=np.full(10,2.))),{}
  system=TaxiForecastSystem.__new__(TaxiForecastSystem);system.service='green';system.multi=FakeMulti();system.one=FakeOne()
  ledger=pd.DataFrame(dict(target_hour=[p.hours[t]]*10,zone_id=p.zones,y_pred=np.full(10,2.),lower=np.zeros(10),upper=np.full(10,5.)))
  # June1 UTC is still May31 in New York: ledger must be validation, not test.
  with patch('forecaster.Panel',return_value=p),patch('forecaster.pd.read_parquet',return_value=ledger) as read:
   result=system.forecast(history,p.hours[t].tz_convert('UTC'))
   self.assertIn('green_validation_90',str(read.call_args.args[0]));self.assertTrue(result.loc[result.horizon.eq(1),'lower90'].notna().all())

if __name__=='__main__':unittest.main(verbosity=2)
