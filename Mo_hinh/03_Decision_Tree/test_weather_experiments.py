"""Check causal weather alignment and experiment-only estimator contracts."""
import tempfile
from pathlib import Path
import unittest
import joblib
import numpy as np
import pandas as pd
from weather_experiments import ContextR2, build_context, F1


class TestWeatherContext(unittest.TestCase):
    def test_past_hour_alignment_groups_and_dst(self):
        times=pd.date_range('2023-03-12 00:00',periods=4,freq='h',tz='America/New_York')
        rows=[]
        for zone in [1,2]:
            for i,t in enumerate(times):
                rows.append(dict(service_type='yellow',zone_id=zone,target_hour=t,
                    is_holiday=0,is_rush_hour=0,precipitation=zone*10+i,
                    temperature_2m=-5+i,wind_speed_10m=3+i))
        frame=pd.DataFrame(rows);context=build_context(frame)
        for zone in [1,2]:
            p=context[context.zone_id.eq(zone)]
            self.assertTrue(pd.isna(p.precipitation_lag1.iloc[0]))
            np.testing.assert_array_equal(p.precipitation_lag1.iloc[1:],np.array([zone*10,zone*10+1,zone*10+2]))
        changed=frame.copy()
        changed.loc[changed.zone_id.eq(1)&changed.target_hour.eq(times[2]),'precipitation']=999
        after=build_context(changed)
        p=after[after.zone_id.eq(1)]
        self.assertEqual(p.precipitation_lag1.iloc[2],11)
        self.assertEqual(p.precipitation_lag1.iloc[3],999)
        self.assertEqual(times[2].hour,3)

    def test_temperature_negative_extra_columns_and_saved_predictions(self):
        rng=np.random.default_rng(8);n=200
        X=pd.DataFrame(dict(zone_id=np.arange(n)%2+1,hour=np.arange(n)%24,
            day_of_week=np.arange(n)%7,is_weekend=(np.arange(n)%7>=5).astype(int)))
        for col in F1[4:]:X[col]=rng.integers(0,40,n).astype(float)
        X['precipitation_lag1']=rng.integers(0,3,n).astype(float)
        X['temperature_2m_lag1']=rng.uniform(-10,20,n)
        y=.5*X.lag_1+3
        m=ContextR2(extra_features=('precipitation_lag1','temperature_2m_lag1'),max_depth=4,min_samples_leaf=10).fit(X,y)
        self.assertEqual(m.n_features_in_,11)
        self.assertEqual(m.expanded_features_,12)
        pred=m.predict(X)
        np.testing.assert_array_equal(pred[:10],m.predict(X.iloc[:10]))
        np.testing.assert_array_equal(pred[::-1],m.predict(X.iloc[::-1]))
        np.testing.assert_array_equal(pred,m.predict(X.assign(precipitation=1e6,temperature_2m=1e6,pickup_count=1e6)))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'context.joblib';joblib.dump(m,path)
            np.testing.assert_array_equal(pred,joblib.load(path).predict(X))
        with self.assertRaises(ValueError):
            m.predict(X.assign(temperature_2m_lag1=np.nan))

    def test_forbidden_features(self):
        X=pd.DataFrame({c:[1.] for c in F1})
        with self.assertRaises(ValueError):
            ContextR2(extra_features=('pickup_count',)).design(X.assign(pickup_count=99))


if __name__=='__main__':unittest.main()
