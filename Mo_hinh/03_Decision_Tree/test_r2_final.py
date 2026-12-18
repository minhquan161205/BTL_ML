"""Focused tests for the self-contained final package."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_tree_r2 import DecisionTreeR2Regressor,F1


class TestFinalR2(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(4);n=500
        self.X=pd.DataFrame(dict(zone_id=np.tile([1,2],n//2),hour=np.arange(n)%24,
                                day_of_week=np.arange(n)%7,is_weekend=(np.arange(n)%7>=5).astype(int)))
        for c in F1[4:]:self.X[c]=rng.integers(0,80,n).astype(float)
        self.y=.6*self.X.lag_1+.3*self.X.lag_168+5

    def test_clone_prefix_permutation_and_round_trip(self):
        m=DecisionTreeR2Regressor(max_depth=5,min_samples_leaf=15).fit(self.X,self.y)
        p=m.predict(self.X)
        np.testing.assert_array_equal(p[:10],m.predict(self.X.iloc[:10]))
        np.testing.assert_array_equal(p[::-1],m.predict(self.X.iloc[::-1]))
        np.testing.assert_array_equal(p,m.predict(self.X.assign(pickup_count=1e9)))
        clone(m)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'m.joblib';joblib.dump(m,f)
            np.testing.assert_array_equal(p,joblib.load(f).predict(self.X))

    def test_leaf_shrinkage_changes_values_not_structure(self):
        plain=DecisionTreeR2Regressor(max_depth=5,min_samples_leaf=15,leaf_prior=0).fit(self.X,self.y)
        smooth=DecisionTreeR2Regressor(max_depth=5,min_samples_leaf=15,leaf_prior=60).fit(self.X,self.y)
        np.testing.assert_array_equal(plain.tree_.tree_.threshold,smooth.tree_.tree_.threshold)
        np.testing.assert_array_equal(plain.tree_.tree_.feature,smooth.tree_.tree_.feature)
        self.assertFalse(np.array_equal(plain.tree_.tree_.value,smooth.tree_.tree_.value))
        self.assertEqual(smooth.expanded_features_,10) # two known zones + 8 original numeric columns

    def test_only_original_f1_columns(self):
        designed=DecisionTreeR2Regressor.design(self.X.assign(lag_ratio=1e6))
        self.assertEqual(list(designed.columns),F1)
        self.assertEqual(designed.shape[1],9)
        pd.testing.assert_frame_equal(designed,self.X[F1].astype(float))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):DecisionTreeR2Regressor().fit(self.X.assign(lag_1=np.nan),self.y)
        with self.assertRaises(ValueError):DecisionTreeR2Regressor().fit(self.X.drop(columns='lag_1'),self.y)



if __name__=='__main__':unittest.main()
