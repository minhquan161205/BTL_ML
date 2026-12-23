"""Offline comparison learners. BatchEnsemble is custom, NOT official TabM.

Seasonal features are reused unchanged from RF V2. Fits use train labels only;
predict requires the contiguous hourly panel immediately following train.
"""
from importlib import import_module
from pathlib import Path
import sys
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
prep=import_module('Chuan_bi_chung.05_Chia_tap_va_tien_xu_ly.preprocessing')
seasonal=import_module('Mo_hinh.04_Random_Forest.rf_v2.train_random_forest')


class ModernRegressor(RegressorMixin,BaseEstimator):
    def __init__(self, kind='hgb', style='seasonal', power=.5, loss='squared_error',
                 max_leaf_nodes=31, min_samples_leaf=40, max_iter=400,
                 learning_rate=.05, l2_regularization=10., weighted=False,
                 width=64, members=4, epochs=40, seed=42):
        self.kind=kind;self.style=style;self.power=power;self.loss=loss
        self.max_leaf_nodes=max_leaf_nodes;self.min_samples_leaf=min_samples_leaf
        self.max_iter=max_iter;self.learning_rate=learning_rate
        self.l2_regularization=l2_regularization;self.weighted=weighted
        self.width=width;self.members=members;self.epochs=epochs;self.seed=seed

    def _design(self, encoded):
        if self.style=='seasonal':
            # Shared settings for both datasets; no per-dataset parameter search.
            return seasonal.features(encoded,pool=.5,days=112,power=self.power,smooth=.1)
        return encoded,np.zeros(len(encoded))

    def _decode(self, residual, level):
        return np.maximum(np.maximum(residual+level,0.)**(1/self.power)-.25,0.)

    def fit(self,X,y):
        self.feature_names_in_=np.asarray(X.columns,dtype=object)
        self.preprocess_=prep.make_preprocessor('F1','tree')
        encoded=self.preprocess_.fit_transform(X)
        matrix,level=self._design(encoded)
        y=np.asarray(y,dtype=float)
        target=(y+.25)**self.power-level
        self.history_=encoded.copy()
        self.n_features_in_=len(X.columns)
        if self.kind=='hgb':
            self.estimator_=HistGradientBoostingRegressor(
                loss=self.loss,max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,max_iter=self.max_iter,
                learning_rate=self.learning_rate,l2_regularization=self.l2_regularization,
                early_stopping=False,random_state=self.seed)
            weights=np.sqrt(y+.25) if self.weighted else None
            self.estimator_.fit(matrix,target,sample_weight=weights)
        elif self.kind=='batch_ensemble':
            self._fit_neural(matrix,target)
        else:raise ValueError('Unknown learner')
        return self

    def _fit_neural(self,matrix,target):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        self.scaler_=StandardScaler().fit(matrix)
        x=torch.as_tensor(self.scaler_.transform(matrix),dtype=torch.float32)
        self.target_scale_=max(float(np.std(target)),1e-6)
        self.target_mean_=float(np.mean(target))
        y=torch.as_tensor((target-self.target_mean_)/self.target_scale_,dtype=torch.float32)
        # Store tensors, not an instance of a nested Python class, in the checkpoint.
        self.nn_shapes_=[matrix.shape[1],self.width,self.width,1]
        params=[]
        for d_in,d_out in zip(self.nn_shapes_[:-1],self.nn_shapes_[1:]):
            w=nn.Parameter(torch.empty(d_in,d_out));nn.init.kaiming_uniform_(w,a=np.sqrt(5))
            r=nn.Parameter(torch.empty(self.members,d_in).bernoulli_(.5).mul_(2).sub_(1))
            s=nn.Parameter(torch.ones(self.members,d_out))
            b=nn.Parameter(torch.zeros(self.members,d_out))
            params.extend([w,r,s,b])
        optimizer=torch.optim.AdamW(params,lr=.001,weight_decay=.001)
        for epoch in range(self.epochs):
            order=torch.randperm(len(x))
            for indices in order.split(1024):
                optimizer.zero_grad(set_to_none=True)
                z=x[indices][:,None,:].expand(-1,self.members,-1)
                for i in range(0,len(params),4):
                    w,r,s,b=params[i:i+4]
                    z=((z*r)@w)*s+b
                    if i+4<len(params):z=torch.relu(z)
                error=z[:,:,0]-y[indices,None]
                # Each member learns separately; average their predictions at inference.
                loss=torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(error))
                loss.backward();optimizer.step()
        self.nn_state_=[p.detach().cpu().numpy().copy() for p in params]

    def _predict_neural(self,matrix):
        import torch
        params=[torch.from_numpy(p) for p in self.nn_state_]
        x=torch.as_tensor(self.scaler_.transform(matrix),dtype=torch.float32)
        result=[]
        with torch.inference_mode():
            for batch in x.split(2048):
                z=batch[:,None,:].expand(-1,self.members,-1)
                for i in range(0,len(params),4):
                    w,r,s,b=params[i:i+4];z=((z*r)@w)*s+b
                    if i+4<len(params):z=torch.relu(z)
                result.append(z[:,:,0].mean(1).numpy())
        return np.concatenate(result)*self.target_scale_+self.target_mean_

    def predict(self,X):
        check_is_fitted(self,'history_')
        encoded=self.preprocess_.transform(X[list(self.feature_names_in_)])
        if self.style=='seasonal':
            matrix,level=self._design(np.vstack([self.history_,encoded]))
            matrix,level=matrix[-len(X):],level[-len(X):]
        else:matrix,level=self._design(encoded)
        residual=self.estimator_.predict(matrix) if self.kind=='hgb' else self._predict_neural(matrix)
        return self._decode(residual,level)


CONFIGURATIONS={
    'HGB_F1_sqrt':dict(style='raw',loss='squared_error',power=.5),
    'HGB_F1_MAE':dict(style='raw',loss='absolute_error',power=1.),
    'HGB_F1_Poisson':dict(style='raw',loss='poisson',power=1.),
    'SeasonalHGB_sqrt_shallow':dict(max_leaf_nodes=15,loss='squared_error'),
    'SeasonalHGB_sqrt_deep':dict(max_leaf_nodes=31,max_iter=600,l2_regularization=20.,loss='squared_error'),
    'SeasonalHGB_sqrt_MAE':dict(loss='absolute_error'),
    'SeasonalHGB_weighted_MAE':dict(loss='absolute_error',weighted=True),
    'SeasonalHGB_count_MAE':dict(loss='absolute_error',power=1.),
    'Seasonal_BatchEnsemble_MLP':dict(kind='batch_ensemble',width=64,members=4,epochs=40),
}
