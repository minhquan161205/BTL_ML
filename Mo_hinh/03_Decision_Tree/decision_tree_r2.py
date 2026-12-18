"""Final shared R2: one CART tree with square-root residuals and leaf shrinkage.

Input: original F1 only (9 features), with zone one-hot encoding and no derived
features. No weather, historical panel buffer, boosting, forest or second
fitted learner. Safe to predict independent F1 rows.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted

F1=['zone_id','hour','day_of_week','is_weekend','lag_1','lag_2','lag_24','lag_168','rolling_mean_24']


class DecisionTreeR2Regressor(RegressorMixin,BaseEstimator):
    def __init__(self,max_depth=10,min_samples_leaf=50,leaf_prior=60.,random_state=42):
        self.max_depth=max_depth
        self.min_samples_leaf=min_samples_leaf
        self.leaf_prior=leaf_prior
        self.random_state=random_state

    @staticmethod
    def design(X):
        if not isinstance(X,pd.DataFrame) or not set(F1).issubset(X):raise ValueError('Expected F1 DataFrame')
        x=X[F1].astype(float).copy()
        if not np.isfinite(x.to_numpy()).all() or (x.to_numpy()<0).any():raise ValueError('Invalid F1')
        return x

    @staticmethod
    def level(X):
        values=X[['lag_1','lag_24','lag_168','rolling_mean_24']].to_numpy(dtype=float)
        return np.sum(values*np.array([[.5,.25,.25,0.]]),axis=1)

    def fit(self,X,y):
        x=self.design(X);y=np.asarray(y,dtype=float)
        if y.shape!=(len(X),) or not np.isfinite(y).all() or (y<0).any():raise ValueError('Invalid target')
        if self.leaf_prior<0:raise ValueError('Negative leaf prior')
        self.preprocess_=ColumnTransformer([
            ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['zone_id']),
            ('num','passthrough',[c for c in x if c!='zone_id'])])
        z=self.preprocess_.fit_transform(x)
        target=(y+.25)**.5-(self.level(X)+.25)**.5
        self.tree_=DecisionTreeRegressor(max_depth=self.max_depth,min_samples_leaf=self.min_samples_leaf,
                                         random_state=self.random_state).fit(z,target,sample_weight=np.ones(len(X)))
        tree=self.tree_.tree_;parents=np.full(tree.node_count,-1,dtype=int)
        for node in range(tree.node_count):
            if tree.children_left[node]>=0:
                parents[tree.children_left[node]]=node;parents[tree.children_right[node]]=node
        raw=tree.value[:,0,0].copy()
        for node in range(1,tree.node_count):
            if tree.children_left[node]==-1:
                n=tree.n_node_samples[node]
                tree.value[node,0,0]=(n*raw[node]+self.leaf_prior*raw[parents[node]])/(n+self.leaf_prior)
        self.n_features_in_=len(F1);self.feature_names_in_=np.array(F1)
        self.expanded_features_=z.shape[1]
        return self

    def predict(self,X):
        check_is_fitted(self,'tree_')
        x=self.design(X)
        raw=self.tree_.predict(self.preprocess_.transform(x))
        transformed=(self.level(X)+.25)**.5+raw
        return np.maximum(np.maximum(transformed,0)**2.-.25,0)


def load_pipeline(path):
    """Load only trusted artifacts. Module must be importable by joblib."""
    import joblib
    return joblib.load(path)


if __name__=='__main__':
    from pathlib import Path
    import argparse,json,sys,joblib
    from importlib import import_module
    from threadpoolctl import threadpool_limits
    here=Path(__file__).resolve().parent;root=here.parents[1]
    sys.path[:0]=[str(here),str(root/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly'),
                  str(root/'Chuan_bi_chung/06_Baseline_va_danh_gia')]
    from split_data import load_split
    from evaluation import regression_metrics
    parser=argparse.ArgumentParser(description='Reproduce the fixed R2 from January-April only; never overwrite frozen pipelines')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads((here/'Ket_qua_chinh/cau_hinh_chot.json').read_text(encoding='utf8'))
    constructor=import_module('decision_tree_r2').DecisionTreeR2Regressor
    summary={}
    with threadpool_limits(limits=1):
        for service,info in config['services'].items():
            data=root/'Chuan_bi_chung/05_Chia_tap_va_tien_xu_ly/Ket_qua'/service.capitalize()
            X,y,_=load_split(data/'01_Train'/f'{service}_train.parquet')
            V,vy,_=load_split(data/'02_Validation'/f'{service}_validation.parquet')
            model=constructor(max_depth=info['params']['max_depth'],min_samples_leaf=50,leaf_prior=60.).fit(X,y)
            stats=regression_metrics(vy,model.predict(V))
            np.testing.assert_allclose([stats['MAE'],stats['RMSE']],
                                       [info['expected_May_MAE'],info['expected_May_RMSE']],rtol=1e-12)
            joblib.dump(model,args.output/f'{service}_r2.joblib');summary[service]=stats
            print('REPRODUCED',service,stats,flush=True)
    (args.output/'reproduction.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
