"""Small paper-guided graph/temporal networks, not an official Graph WaveNet reproduction."""
from common import *
import torch
from torch import nn
from torch.nn import functional as F

class GraphTCN(nn.Module):
 def __init__(self,graph,adjacency,width=24):
  super().__init__();self.graph=graph;self.register_buffer('fixed',torch.tensor(adjacency))
  self.emb=nn.Parameter(torch.randn(10,8)*.1);self.right=nn.Parameter(torch.randn(8,10)*.1)
  self.project=nn.Conv2d(5,width,1);self.temporal=nn.ModuleList([nn.Conv2d(width,width*2,(1,3),dilation=(1,d)) for d in [1,2,4,8]])
  self.mix=nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(4)]);self.norm=nn.ModuleList([nn.GroupNorm(1,width) for _ in range(4)])
  self.head=nn.Sequential(nn.Linear(width+8+5,width),nn.GELU(),nn.Linear(width,3))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,x,future):
  z=self.project(x)
  A=self.fixed
  if self.graph=='adaptive':A=(A+torch.softmax(torch.relu(self.emb@self.right),dim=-1))/2
  for i,d in enumerate([1,2,4,8]):
   f,g=self.temporal[i](F.pad(z,(2*d,0))).chunk(2,dim=1);v=torch.tanh(f)*torch.sigmoid(g)
   if self.graph!='none':v=(v+torch.einsum('ij,bcjt->bcit',A,v))/2
   z=self.norm[i](z+self.mix[i](F.dropout(v,.1,self.training)))
  final=z[:,:,:,-1].transpose(1,2);b=len(x)
  state=final[:,:,None,:].expand(-1,-1,6,-1);embedding=self.emb[None,:,None,:].expand(b,-1,6,-1)
  calendar=future[:,None,:,:].expand(-1,10,-1,-1)
  return self.head(torch.cat([state,embedding,calendar],-1))

class GraphLearner:
 def __init__(self,graph,seed=42,steps=1200,context=48):self.graph=graph;self.seed=seed;self.steps=steps;self.context=context
 def inputs(self,p,t):
  index=t[:,None]-np.arange(self.context,0,-1)[None,:]
  history=(np.log1p(p.y[index])-self.mean)/self.std
  stamps=p.hours[index.ravel()];hour=stamps.hour.to_numpy().reshape(len(t),self.context);dow=stamps.dayofweek.to_numpy().reshape(len(t),self.context)
  cal=np.stack([np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24),np.sin(dow*2*np.pi/7),np.cos(dow*2*np.pi/7)],-1)
  cal=np.broadcast_to(cal[:,:,None,:],(len(t),self.context,10,4))
  matrix=np.concatenate([history[...,None],cal],-1).transpose(0,3,2,1).copy()
  stamp=p.hours[(t[:,None]+np.arange(6)).ravel()];h=stamp.hour.to_numpy().reshape(len(t),6);d=stamp.dayofweek.to_numpy().reshape(len(t),6)
  future=np.stack([np.sin(h*2*np.pi/24),np.cos(h*2*np.pi/24),np.sin(d*2*np.pi/7),np.cos(d*2*np.pi/7),(d>=5).astype(float)],-1)
  base=np.stack([p.y[t+k-168] for k in range(6)],-1)
  return torch.tensor(matrix,dtype=torch.float32),torch.tensor(future,dtype=torch.float32),torch.tensor(base,dtype=torch.float32)
 def fit(self,p,t,end):
  torch.manual_seed(self.seed);self.mean=np.log1p(p.y[:end]).mean(0);self.std=np.maximum(np.log1p(p.y[:end]).std(0),.25)
  self.scale=np.maximum(p.y[:end].mean(0),1).astype('float32');self.model=GraphTCN(self.graph,p.adjacency)
  x,f,b=self.inputs(p,t);y=torch.tensor(p.labels(t),dtype=torch.float32);scale=torch.tensor(self.scale)[None,:,None,None]
  optimizer=torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.003)
  q=torch.tensor([.1,.5,.9]);self.trace=[];self.model.train()
  for step in range(self.steps):
   ids=torch.randint(len(t),(48,));optimizer.zero_grad(set_to_none=True)
   residual=self.model(x[ids],f[ids]);pred=(torch.relu(torch.sqrt(b[ids][...,None]+.25)+torch.sqrt(scale)*residual)**2-.25).clamp_min(0)
   error=(y[ids][...,None]-pred)/scale
   loss=torch.maximum(q*error,(q-1)*error).mean()+.01*(residual**2).mean()
   if not torch.isfinite(loss):raise ValueError('Nonfinite graph loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(self.model.parameters(),2.);optimizer.step()
   if step%300==0 or step==self.steps-1:self.trace.append(float(loss.detach()));print('GRAPH STEP',p.service,self.graph,self.seed,step+1,round(self.trace[-1],5),flush=True)
  self.model.eval();return self
 def predict(self,p,t):
  predictions=[]
  scale=torch.tensor(self.scale)[None,:,None,None]
  with torch.inference_mode():
   for chunk in np.array_split(t,max(1,int(np.ceil(len(t)/128)))):
    x,f,b=self.inputs(p,chunk);res=self.model(x,f)
    pred=(torch.relu(torch.sqrt(b[...,None]+.25)+torch.sqrt(scale)*res)**2-.25).clamp_min(0)
    predictions.append(torch.sort(pred,dim=-1).values.numpy())
  result=np.concatenate(predictions)
  return result[:,:,:,1],result[:,:,:,0],result[:,:,:,2]
