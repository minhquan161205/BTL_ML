"""Normalization/core-block ablations, still custom PyTorch implementations.

Reference for per-(time,channel) BatchNorm and a single temporal projection:
https://github.com/google-research/google-research/blob/master/tsmixer/tsmixer_basic/models/tsmixer.py
This does not execute or claim to reproduce Google's TensorFlow benchmark.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from temporal_models import MixerBlock
from revisions import RevisionLearner

CONFIGS={
 'TSMixer_BN_residual168_cov45':dict(family='tsmixer',style='residual',context=168,budget_factor=1,cov45=True,reference_core=False),
 'TSMixer_reference_direct168':dict(family='tsmixer',style='direct',context=168,budget_factor=1,cov45=False,reference_core=True),
 'TSMixer_reference_residual168_cov45':dict(family='tsmixer',style='residual',context=168,budget_factor=1,cov45=True,reference_core=True),
 'TSMixer_reference_residual168_cov45_long':dict(family='tsmixer',style='residual',context=168,budget_factor=3,cov45=True,reference_core=True),
}

class PanelBatchNorm(nn.Module):
 def __init__(self,L):super().__init__();self.norm=nn.BatchNorm1d(L*10)
 def forward(self,x):return self.norm(x.flatten(1)).reshape_as(x)

class ReferenceBlock(nn.Module):
 def __init__(self,L):
  super().__init__();self.n1=PanelBatchNorm(L);self.n2=PanelBatchNorm(L)
  self.temporal=nn.Linear(L,L)
  self.channels=nn.Sequential(nn.Linear(10,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,10),nn.Dropout(.1))
  self.drop=nn.Dropout(.1)
 def forward(self,x):
  z=self.n1(x).transpose(1,2);x=x+self.drop(F.relu(self.temporal(z)).transpose(1,2))
  return x+self.channels(self.n2(x))

class NormalizedMixer(nn.Module):
 def __init__(self,L,cov_dim,reference):
  super().__init__()
  if reference:self.blocks=nn.Sequential(ReferenceBlock(L),ReferenceBlock(L))
  else:
   blocks=[MixerBlock(L),MixerBlock(L)]
   for b in blocks:b.n1=PanelBatchNorm(L);b.n2=PanelBatchNorm(L)
   self.blocks=nn.Sequential(*blocks)
  self.time_head=nn.Linear(L,1)
  self.fusion=nn.Sequential(nn.Linear(cov_dim+1,48),nn.ReLU(),nn.Dropout(.1),nn.Linear(48,1))
  nn.init.zeros_(self.fusion[-1].weight);nn.init.zeros_(self.fusion[-1].bias)
 def forward(self,b):
  h=self.time_head(self.blocks(b['hist']).transpose(1,2)).squeeze(-1)
  return self.fusion(torch.cat([h[:,:,None],b['cov']],-1)).squeeze(-1)

class NormalizedLearner(RevisionLearner):
 def fit(self,panel,log=None):
  torch.manual_seed(self.seed);self.train=panel;self.L=self.settings['context'];self.family='tsmixer'
  self.residual=self.settings['style']=='residual';self.center=panel.sqrt.mean(0).astype('float32')
  offset=panel.level if self.residual else self.center[None,:]
  self.scale=np.maximum((panel.sqrt-offset).std(0),.5).astype('float32')
  self.count_scale=np.maximum(panel.y.mean(0),1).astype('float32')
  self.causal_scaler=StandardScaler().fit(panel.causal.reshape(-1,8));self.cov_dim=45 if self.settings['cov45'] else 8
  if self.settings['cov45']:self.cov_scaler=StandardScaler().fit(self.design(panel).reshape(-1,45))
  self.model=NormalizedMixer(self.L,self.cov_dim,self.settings['reference_core'])
  self.parameter_count=sum(p.numel() for p in self.model.parameters())
  self.model.train();opt=torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.001)
  data=self.arrays(panel);rng=np.random.default_rng(self.seed);self.trace=[]
  for step in range(self.steps):
   t=rng.integers(self.L,panel.n,size=48);z=np.zeros(len(t),dtype=int);b=self.batch(data,t,z)
   opt.zero_grad(set_to_none=True);loss=F.smooth_l1_loss(self.model(b),b['target'])
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),1.);opt.step()
   if step%40==0 or step+1==self.steps:
    self.trace.append(dict(step=step+1,loss=float(loss.detach())))
    if log:log(step+1,float(loss.detach()))
  self.model.eval();return self
