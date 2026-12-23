"""Declared second-stage refinements; never select using June.

Count-scale-aware NB dispersion; explicit 8-versus-45-covariate ablations;
separate 400-versus-1200-step budget comparisons. Still custom models.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from temporal_models import Learner,DeepAR,TSMixer,TFT,rf

CONFIGS={
 'DeepAR_scaled_direct48':dict(family='deepar',style='direct',context=48,budget_factor=1,cov45=False),
 'DeepAR_scaled_residual48':dict(family='deepar',style='residual',context=48,budget_factor=1,cov45=False),
 'DeepAR_scaled_direct48_long':dict(family='deepar',style='direct',context=48,budget_factor=3,cov45=False),
 'DeepAR_scaled_residual48_long':dict(family='deepar',style='residual',context=48,budget_factor=3,cov45=False),
 'TSMixer_residual168_cov45':dict(family='tsmixer',style='residual',context=168,budget_factor=1,cov45=True),
 'TSMixer_residual168_cov45_long':dict(family='tsmixer',style='residual',context=168,budget_factor=3,cov45=True),
 'TFT_residual48_cov45':dict(family='tft',style='residual',context=48,budget_factor=1,cov45=True),
 'TFT_residual48_cov45_long':dict(family='tft',style='residual',context=48,budget_factor=3,cov45=True),
}

class ScaledDeepAR(DeepAR):
 def forward(self,b):
  mu,shape=super().forward(b)
  # An explicit alternative parameterization of dispersion, not clipping y.
  return mu,shape*b['count_scale'][:,None]

class RevisionLearner(Learner):
 def __init__(self,settings,seed=42,steps=400):
  super().__init__(settings,seed,steps*settings['budget_factor'])
 def design(self,p):
  encoded=p.encoder.transform(p.X)
  design,_=rf.features(encoded,pool=.5,days=112,power=.5,smooth=.1)
  return design.reshape(p.n,10,-1).astype('float32')
 def arrays(self,p):
  out=super().arrays(p)
  if self.settings['cov45']:
   design=self.design(p)
   out['cov']=self.cov_scaler.transform(design.reshape(-1,45)).reshape(p.n,10,45).astype('float32')
  return out
 def fit(self,panel,log=None):
  torch.manual_seed(self.seed);self.train=panel;self.L=self.settings['context'];self.family=self.settings['family']
  self.residual=self.settings['style']=='residual';self.center=panel.sqrt.mean(0).astype('float32')
  offset=panel.level if self.residual else self.center[None,:]
  self.scale=np.maximum((panel.sqrt-offset).std(0),.5).astype('float32')
  self.count_scale=np.maximum(panel.y.mean(0),1).astype('float32')
  self.causal_scaler=StandardScaler().fit(panel.causal.reshape(-1,8))
  self.cov_dim=45 if self.settings['cov45'] else 8
  if self.settings['cov45']:self.cov_scaler=StandardScaler().fit(self.design(panel).reshape(-1,45))
  self.model=ScaledDeepAR(self.residual) if self.family=='deepar' else (TSMixer(self.L,self.cov_dim) if self.family=='tsmixer' else TFT(self.cov_dim))
  self.parameter_count=sum(p.numel() for p in self.model.parameters())
  self.model.train();opt=torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.001)
  data=self.arrays(panel);rng=np.random.default_rng(self.seed);self.trace=[]
  for step in range(self.steps):
   origins=rng.integers(self.L,panel.n,size=48 if self.family=='tsmixer' else 96);zones=rng.integers(0,10,size=len(origins))
   b=self.batch(data,origins,zones);opt.zero_grad(set_to_none=True);out=self.model(b)
   if self.family=='deepar':
    mu,r=out;mu=mu[:,-24:].double();r=r[:,-24:].double();y=b['counts'][:,-24:].double()
    loss=-torch.distributions.NegativeBinomial(r,logits=mu.log()-r.log()).log_prob(y).mean().float()
   elif self.family=='tft':
    error=b['target'][:,None]-out;q=torch.tensor([.1,.5,.9]);loss=torch.maximum(q*error,(q-1)*error).mean()
   else:loss=F.smooth_l1_loss(out,b['target'])
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),1.);opt.step()
   if step%40==0 or step+1==self.steps:
    self.trace.append(dict(step=step+1,loss=float(loss.detach())))
    if log:log(step+1,float(loss.detach()))
  self.model.eval();return self
