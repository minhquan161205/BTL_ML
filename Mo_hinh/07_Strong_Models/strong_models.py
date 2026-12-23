"""Official XGBoost/LightGBM/CatBoost/TabM learners, isolated from main models."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'outputs/modern_model_deps'),str(ROOT/'Mo_hinh/06_Modern_Models')]
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from modern_models import ModernRegressor,prep


class StrongRegressor(ModernRegressor):
    def fit(self,X,y):
        self.feature_names_in_=np.asarray(X.columns,dtype=object)
        self.preprocess_=prep.make_preprocessor('F1','tree')
        encoded=self.preprocess_.fit_transform(X)
        matrix,level=self._design(encoded)
        y=np.asarray(y,dtype=float)
        target=(y+.25)**self.power-level
        self.history_=encoded.copy();self.n_features_in_=len(X.columns)
        if self.kind=='lightgbm':
            from lightgbm import LGBMRegressor
            self.estimator_=LGBMRegressor(objective=self.loss,n_estimators=self.max_iter,
                learning_rate=self.learning_rate,num_leaves=self.max_leaf_nodes,
                min_child_samples=self.min_samples_leaf,reg_lambda=self.l2_regularization,
                n_jobs=3,random_state=self.seed,verbosity=-1)
        elif self.kind=='xgboost':
            from xgboost import XGBRegressor
            self.estimator_=XGBRegressor(objective=self.loss,n_estimators=self.max_iter,
                learning_rate=self.learning_rate,max_depth=5,max_leaves=self.max_leaf_nodes,
                min_child_weight=max(1,self.min_samples_leaf/4),reg_lambda=self.l2_regularization,
                tree_method='hist',n_jobs=3,random_state=self.seed)
        elif self.kind=='catboost':
            from catboost import CatBoostRegressor
            self.estimator_=CatBoostRegressor(loss_function=self.loss,iterations=self.max_iter,
                learning_rate=self.learning_rate,depth=6,l2_leaf_reg=self.l2_regularization,
                thread_count=3,random_seed=self.seed,verbose=False,allow_writing_files=False,
                has_time=True)
            if self.style=='raw':
                self.cat_columns_=['zone_id','hour','day_of_week','is_weekend']
                data=X.copy()
                for col in self.cat_columns_:data[col]=data[col].astype(str)
                self.estimator_.fit(data,target,cat_features=self.cat_columns_)
                return self
        elif self.kind=='tabm_official':
            self._fit_tabm(matrix,target)
            return self
        else:raise ValueError('Unsupported official model')
        self.estimator_.fit(matrix,target)
        return self

    def _fit_tabm(self,matrix,target):
        import tabm
        torch.manual_seed(self.seed)
        self.scaler_=StandardScaler().fit(matrix)
        x=torch.as_tensor(self.scaler_.transform(matrix),dtype=torch.float32)
        self.target_mean_=float(target.mean());self.target_scale_=max(float(target.std()),1e-6)
        y=torch.as_tensor((target-self.target_mean_)/self.target_scale_,dtype=torch.float32)
        self.tabm_model_=tabm.TabM.make(n_num_features=matrix.shape[1],cat_cardinalities=None,
            d_out=1,n_blocks=3,d_block=self.width,dropout=.1,k=self.members)
        optimizer=torch.optim.AdamW(self.tabm_model_.parameters(),lr=.001,weight_decay=.001)
        self.tabm_model_.train()
        for epoch in range(self.epochs):
            for idx in torch.randperm(len(x)).split(1024):
                optimizer.zero_grad(set_to_none=True)
                pred=self.tabm_model_(x[idx])[:,:,0]
                loss=torch.nn.functional.mse_loss(pred,y[idx,None].expand_as(pred))
                loss.backward();optimizer.step()
        self.tabm_model_.eval()

    def predict(self,X):
        check_is_fitted(self,'history_')
        if self.kind=='catboost' and self.style=='raw':
            data=X[list(self.feature_names_in_)].copy()
            for col in self.cat_columns_:data[col]=data[col].astype(str)
            return self._decode(self.estimator_.predict(data),np.zeros(len(X)))
        encoded=self.preprocess_.transform(X[list(self.feature_names_in_)])
        if self.style=='seasonal':
            matrix,level=self._design(np.vstack([self.history_,encoded]));matrix,level=matrix[-len(X):],level[-len(X):]
        else:matrix,level=self._design(encoded)
        if self.kind=='tabm_official':
            x=torch.as_tensor(self.scaler_.transform(matrix),dtype=torch.float32)
            with torch.inference_mode():
                pred=np.concatenate([self.tabm_model_(part)[:,:,0].mean(1).numpy() for part in x.split(2048)])
            residual=pred*self.target_scale_+self.target_mean_
        else:residual=self.estimator_.predict(matrix)
        return self._decode(residual,level)


CONFIGURATIONS={
    'LightGBM_F1_Poisson':dict(kind='lightgbm',style='raw',power=1.,loss='poisson',max_iter=600),
    'LightGBM_seasonal_sqrt':dict(kind='lightgbm',loss='regression',max_leaf_nodes=15,max_iter=600),
    'LightGBM_seasonal_MAE':dict(kind='lightgbm',loss='mae',max_iter=600),
    'LightGBM_seasonal_count_MAE':dict(kind='lightgbm',power=1.,loss='mae',max_leaf_nodes=15,max_iter=600),
    'XGBoost_F1_Poisson':dict(kind='xgboost',style='raw',power=1.,loss='count:poisson',max_iter=600),
    'XGBoost_seasonal_sqrt':dict(kind='xgboost',loss='reg:squarederror',max_iter=600),
    'XGBoost_seasonal_count_MAE':dict(kind='xgboost',power=1.,loss='reg:absoluteerror',max_iter=600),
    'CatBoost_F1_native':dict(kind='catboost',style='raw',loss='RMSE',max_iter=800),
    'CatBoost_seasonal_sqrt':dict(kind='catboost',loss='RMSE',max_iter=800),
    'CatBoost_seasonal_count_MAE':dict(kind='catboost',power=1.,loss='MAE',max_iter=800),
    'TabM_official_F1':dict(kind='tabm_official',style='raw',width=128,members=8,epochs=50),
    'TabM_official_seasonal':dict(kind='tabm_official',width=128,members=8,epochs=50),
}
