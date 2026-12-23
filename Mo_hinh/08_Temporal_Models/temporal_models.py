"""Compact paper-guided implementations, NOT official library reproductions.

DeepAR: autoregressive LSTM, teacher forcing, negative-binomial likelihood.
TSMixer: temporal/feature residual MLP blocks on the ten-zone panel.
TFT: static contexts, variable selection, encoder/decoder LSTMs, gated
enrichment, shared-value interpretable attention, quantile head (horizon=1).
All models are trained from scratch; no externally pretrained parameters.
"""
from pathlib import Path
from importlib import import_module
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
prep=import_module('Chuan_bi_chung.05_Chia_tap_va_tien_xu_ly.preprocessing')
rf=import_module('Mo_hinh.04_Random_Forest.rf_v2.train_random_forest')

CONFIGS={
 'DeepAR_NB_direct_48':dict(family='deepar',style='direct',context=48),
 'DeepAR_NB_residual_48':dict(family='deepar',style='residual',context=48),
 'DeepAR_NB_residual_168':dict(family='deepar',style='residual',context=168),
 'TSMixer_direct_168':dict(family='tsmixer',style='direct',context=168),
 'TSMixer_residual_168':dict(family='tsmixer',style='residual',context=168),
 'TSMixer_residual_336':dict(family='tsmixer',style='residual',context=336),
 'TFT_compact_direct_48':dict(family='tft',style='direct',context=48),
 'TFT_compact_residual_48':dict(family='tft',style='residual',context=48),
 'TFT_compact_residual_168':dict(family='tft',style='residual',context=168),
}

class Panel:
 def __init__(self,X,y,keys,encoder=None):
  self.X=X.reset_index(drop=True);self.y=np.asarray(y,dtype=float).reshape(-1,10)
  self.keys=keys.reset_index(drop=True);self.n=len(self.y)
  assert len(X)%10==0 and np.isfinite(self.y).all()
  self.encoder=encoder or prep.make_preprocessor('F1','tree')
  encoded=self.encoder.fit_transform(X) if encoder is None else self.encoder.transform(X)
  _,self.level=rf.features(encoded,pool=.5,days=112,power=.5,smooth=.1)
  self.level=self.level.reshape(self.n,10).astype('float32')
  hour,dow,lags=rf.unpack(encoded)
  self.prev=lags[:,:,0].astype('float32')
  cyc=np.column_stack([np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24),
                      np.sin(dow*2*np.pi/7),np.cos(dow*2*np.pi/7),(dow>=5).astype(float)])
  self.calendar=np.broadcast_to(cyc[:,None,:],(self.n,10,5)).copy().astype('float32')
  # At origin t these are all available: y[t-1], y[t-24], y[t-168].
  self.causal=np.concatenate([np.sqrt(lags[:,:,[0,2,3]]+.25),self.calendar],axis=-1).astype('float32')
  self.sqrt=np.sqrt(self.y+.25).astype('float32')

class GLU(nn.Module):
 def __init__(self,d):super().__init__();self.fc=nn.Linear(d,2*d)
 def forward(self,x):a,b=self.fc(x).chunk(2,-1);return a*torch.sigmoid(b)

class GRN(nn.Module):
 def __init__(self,di,d,do=None,context=False):
  super().__init__();do=do or d
  self.a=nn.Linear(di,d);self.b=nn.Linear(d,do);self.c=nn.Linear(d,d,bias=False) if context else None
  self.skip=nn.Identity() if di==do else nn.Linear(di,do)
  self.drop=nn.Dropout(.1);self.gate=GLU(do);self.norm=nn.LayerNorm(do)
 def forward(self,x,c=None):
  z=self.a(x)
  if self.c is not None:
   while c.ndim<z.ndim:c=c.unsqueeze(1)
   z=z+self.c(c)
  return self.norm(self.skip(x)+self.gate(self.drop(self.b(F.elu(z)))))

class VSN(nn.Module):
 def __init__(self,n,d):
  super().__init__();self.variables=nn.ModuleList([GRN(1,d) for _ in range(n)])
  self.weights=GRN(n,d,n,context=True)
 def forward(self,x,c):
  v=torch.stack([net(x[...,i:i+1]) for i,net in enumerate(self.variables)],-2)
  w=self.weights(x,c).softmax(-1)
  return (v*w.unsqueeze(-1)).sum(-2),w

class DeepAR(nn.Module):
 def __init__(self,residual,d=24):
  super().__init__();self.residual=residual;self.embed=nn.Embedding(10,8)
  self.rnn=nn.LSTM(16,d,batch_first=True);self.head=nn.Linear(d,2)
  nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,b):
  emb=self.embed(b['zone'])[:,None,:].expand(-1,b['seq'].shape[1],-1)
  h,_=self.rnn(torch.cat([b['seq'],emb],-1));a,r=self.head(h).unbind(-1)
  # Positive count-space offset, not a count likelihood on signed residuals.
  anchor=b['base'] if self.residual else b['count_scale'][:,None].expand_as(a)
  mu=(anchor+.25)*torch.exp(a.clamp(-5,5));shape=F.softplus(r)+.01
  return mu.clamp(1e-5,1e6),shape

class MixerBlock(nn.Module):
 def __init__(self,L):
  super().__init__();self.n1=nn.LayerNorm(10);self.n2=nn.LayerNorm(10)
  self.time=nn.Sequential(nn.Linear(L,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,L))
  self.channel=nn.Sequential(nn.Linear(10,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,10))
 def forward(self,x):
  x=x+self.time(self.n1(x).transpose(1,2)).transpose(1,2)
  return x+self.channel(self.n2(x))

class TSMixer(nn.Module):
 def __init__(self,L,cov_dim):
  super().__init__();self.blocks=nn.Sequential(MixerBlock(L),MixerBlock(L))
  self.time_head=nn.Linear(L,1)
  self.fusion=nn.Sequential(nn.Linear(cov_dim+1,48),nn.ReLU(),nn.Dropout(.1),nn.Linear(48,1))
  nn.init.zeros_(self.fusion[-1].weight);nn.init.zeros_(self.fusion[-1].bias)
 def forward(self,b):
  h=self.time_head(self.blocks(b['hist']).transpose(1,2)).squeeze(-1)
  return self.fusion(torch.cat([h[:,:,None],b['cov']],-1)).squeeze(-1)

class TFT(nn.Module):
 def __init__(self,cov_dim,d=24):
  super().__init__();self.d=d;self.heads=4;self.embed=nn.Embedding(10,d)
  self.static=nn.ModuleList([GRN(d,d) for _ in range(4)])
  self.hist_vsn=VSN(8,d);self.future_vsn=VSN(7,d)
  self.encoder=nn.LSTM(d,d,batch_first=True);self.decoder=nn.LSTM(d,d,batch_first=True)
  self.localgate=GLU(d);self.localnorm=nn.LayerNorm(d)
  self.enrich=GRN(d,d,context=True)
  self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d//4)
  self.attout=nn.Linear(d//4,d);self.attgate=GLU(d);self.attnorm=nn.LayerNorm(d)
  self.position=GRN(d,d);self.finalgate=GLU(d);self.finalnorm=nn.LayerNorm(d)
  self.head=nn.Sequential(nn.Linear(d+cov_dim,48),nn.ELU(),nn.Dropout(.1),nn.Linear(48,3))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,b):
  s=self.embed(b['zone']);c,h0,c0,en=[g(s) for g in self.static]
  past,_=self.hist_vsn(b['seq'],c);future,_=self.future_vsn(b['future'],c)
  enc,(hn,cn)=self.encoder(past,(h0[None],c0[None]))
  dec,_=self.decoder(future[:,None,:],(hn,cn))
  inputs=torch.cat([past,future[:,None,:]],1);local=self.localnorm(inputs+self.localgate(torch.cat([enc,dec],1)))
  enriched=self.enrich(local,en);B,N,D=enriched.shape
  q=self.q(enriched[:,-1:]).view(B,1,4,D//4).transpose(1,2)
  k=self.k(enriched).view(B,N,4,D//4).transpose(1,2)
  attention=(q@k.transpose(-1,-2)/(D//4)**.5).softmax(-1)
  value=self.v(enriched)[:,None].expand(-1,4,-1,-1)
  attended=(attention@value).mean(1).squeeze(1)
  z=self.attnorm(enriched[:,-1]+self.attgate(self.attout(attended)))
  z=self.finalnorm(local[:,-1]+self.finalgate(self.position(z)))
  return self.head(torch.cat([z,b['cov']],-1)).sort(-1).values

class Learner:
 def __init__(self,settings,seed=42,steps=160):
  self.settings=dict(settings);self.seed=seed;self.steps=steps
 def fit(self,panel,log=None):
  torch.manual_seed(self.seed);self.train=panel;self.L=self.settings['context'];self.family=self.settings['family']
  self.residual=self.settings['style']=='residual'
  self.offset=panel.level if self.residual else np.broadcast_to(panel.sqrt.mean(0),(panel.n,10)).copy()
  self.center=panel.sqrt.mean(0).astype('float32')
  target=panel.sqrt-self.offset
  self.scale=np.maximum(target.std(0),.5).astype('float32')
  self.count_scale=np.maximum(panel.y.mean(0),1).astype('float32')
  self.causal_scaler=StandardScaler().fit(panel.causal.reshape(-1,8))
  # Keep the covariates identical in direct/residual ablations. No 45-column
  # RF feature expansion is fed into the learners; only its causal prior.
  self.cov_dim=8
  self.model=DeepAR(self.residual) if self.family=='deepar' else (TSMixer(self.L,self.cov_dim) if self.family=='tsmixer' else TFT(self.cov_dim))
  self.parameter_count=sum(p.numel() for p in self.model.parameters())
  self.model.train();optimizer=torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.001)
  data=self.arrays(panel);rng=np.random.default_rng(self.seed)
  trace=[]
  for step in range(self.steps):
   origins=rng.integers(self.L,panel.n,size=48 if self.family=='tsmixer' else 96)
   zones=rng.integers(0,10,size=len(origins))
   batch=self.batch(data,origins,zones);optimizer.zero_grad(set_to_none=True)
   out=self.model(batch)
   if self.family=='deepar':
    mu,r=out;mu=mu[:,-24:].double();r=r[:,-24:].double();y=batch['counts'][:,-24:].double()
    dist=torch.distributions.NegativeBinomial(total_count=r,logits=mu.log()-r.log())
    loss=-dist.log_prob(y).mean().float()
   else:
    target=batch['target']
    if self.family=='tft':
     error=target[:,None]-out;quant=torch.tensor([.1,.5,.9]);loss=torch.maximum(quant*error,(quant-1)*error).mean()
    else:loss=F.smooth_l1_loss(out,target)
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),1.);optimizer.step()
   if step%40==0 or step+1==self.steps:
    trace.append(dict(step=step+1,loss=float(loss.detach())))
    if log:log(step+1,float(loss.detach()))
  self.trace=trace;self.model.eval();return self
 def arrays(self,p):
  z=self.causal_scaler.transform(p.causal.reshape(-1,8)).reshape(p.n,10,8).astype('float32')
  cov=z
  offset=p.level if self.residual else np.broadcast_to(self.center,(p.n,10))
  return dict(seq=z,cov=cov,offset=offset,base=np.maximum(p.level**2-.25,0),
       hist=((p.sqrt-offset)/self.scale).astype('float32'),target=((p.sqrt-offset)/self.scale).astype('float32'),counts=p.y.astype('float32'))
 def batch(self,a,origins,zones):
  t=np.asarray(origins);z=np.asarray(zones);past=t[:,None]-np.arange(self.L,0,-1)
  if self.family=='tsmixer':
   return dict(hist=torch.from_numpy(a['hist'][past]),cov=torch.from_numpy(a['cov'][t]),target=torch.from_numpy(a['target'][t]))
  seq_idx=past+1 if self.family=='deepar' else past
  seq=a['seq'][seq_idx,z[:,None]]
  future=a['seq'][t,z][:,1:] # exclude lag_1; decoder knows calendar + lag24/168
  return dict(seq=torch.from_numpy(seq),zone=torch.from_numpy(z.astype('int64')),
       future=torch.from_numpy(future),cov=torch.from_numpy(a['cov'][t,z]),
       base=torch.from_numpy(a['base'][seq_idx,z[:,None]].astype('float32')),
       count_scale=torch.from_numpy(self.count_scale[z]),
       counts=torch.from_numpy(a['counts'][seq_idx,z[:,None]]),target=torch.from_numpy(a['target'][t,z]))
 def predict(self,p,start,stop=None):
  from scipy.stats import nbinom
  stop=p.n if stop is None else stop;a=self.arrays(p);self.model.eval()
  points=[];lo=[];hi=[]
  # Same rolling information set for every architecture. Never pass y[t].
  indices=np.arange(start,stop)
  with torch.inference_mode():
   for ts in np.array_split(indices,max(1,int(np.ceil(len(indices)/(32 if self.family=='tsmixer' else 12))))):
    if self.family=='tsmixer':t=ts;z=np.zeros(len(t),dtype=int)
    else:t=np.repeat(ts,10);z=np.tile(np.arange(10),len(ts))
    b=self.batch(a,t,z);out=self.model(b)
    if self.family=='deepar':
     mu,r=[v[:,-1].numpy().astype(float) for v in out];pnb=r/(r+mu)
     q=np.stack([nbinom.ppf(v,r,pnb) for v in [.1,.5,.9]],-1)
     pred=q[:,1].reshape(-1,10);low=q[:,0].reshape(-1,10);high=q[:,2].reshape(-1,10)
    elif self.family=='tft':
     q=out.numpy().reshape(-1,10,3)*self.scale[None,:,None]+a['offset'][ts,:,None]
     q=np.maximum(np.maximum(q,0)**2-.25,0);pred=q[:,:,1];low=q[:,:,0];high=q[:,:,2]
    else:
     transformed=out.numpy()*self.scale+a['offset'][ts]
     pred=np.maximum(np.maximum(transformed,0)**2-.25,0);low=high=np.full_like(pred,np.nan)
    points.append(pred);lo.append(low);hi.append(high)
  return np.concatenate(points).ravel(),np.concatenate(lo).ravel(),np.concatenate(hi).ravel()
