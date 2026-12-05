import warnings
import numpy as np,pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import ElasticNet
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import precision_recall_curve
from .common import *
from .rules import *
def logit(p):
 p=np.clip(np.asarray(p,float),1e-12,1-1e-12);return np.log(p/(1-p))
def threshold(y,s):
 check(len(np.unique(y))==2,'Teacher hard class absent')
 pr,re,t=precision_recall_curve(y,s);f=2*pr[:-1]*re[:-1]/(pr[:-1]+re[:-1]+1e-15)
 return float(t[np.argmax(f)])
def prepare_design(z,target):
 # The same Discovery Gram matrix is reused; no model selection information added.
 mu=np.asarray(z,float).mean(0);sd=np.asarray(z,float).std(0);sd=np.where(sd>1e-12,sd,1.)
 q=np.asfortranarray((z-mu)/sd);yc=np.asarray(target,float)-np.mean(target)
 return {'mu':mu,'sd':sd,'q':q,'gram':q.T@q,'xty':q.T@yc,'yc':yc,'target_mean':float(np.mean(target))}
def ridge_coef(gram,xty,alpha,support=None):
 idx=np.arange(len(xty)) if support is None else np.flatnonzero(support);coef=np.zeros(len(xty))
 if len(idx):
  a=gram[np.ix_(idx,idx)].copy();a.flat[::len(idx)+1]+=alpha
  coef[idx]=solve(a,xty[idx],assume_a='pos',check_finite=True)
 return coef
def fit(z,target,y,rules,candidate,cfg,design_cache=None):
 d=prepare_design(z,target) if design_cache is None else design_cache
 mu,sd,q,gram,xty=d['mu'],d['sd'],d['q'],d['gram'],d['xty'];cost=np.ones(z.shape[1]);b=d['target_mean']
 if candidate['learner']=='ACTIVE':cost=1+candidate['gamma']*mu
 metadata={}
 if candidate['learner']=='RIDGE':coef=ridge_coef(gram,xty,cfg['ridge_alpha'])
 else:
  ratio=candidate['ratio'];amax=float(np.max(abs(xty/cost))/len(target)/ratio);alpha=max(amax*candidate['fraction'],1e-12)
  design=q if np.all(cost==1) else np.asfortranarray(q/cost)
  g=gram if np.all(cost==1) else gram/(cost[:,None]*cost[None,:])
  with warnings.catch_warnings():
   warnings.simplefilter('error',ConvergenceWarning)
   est=ElasticNet(alpha=alpha,l1_ratio=ratio,tol=cfg['convergence_tol'],max_iter=cfg['max_iter'],selection='cyclic',fit_intercept=False,precompute=g).fit(design,d['yc'])
  coef=est.coef_;metadata={'alpha_max':amax,'alpha':alpha,'iterations':int(est.n_iter_),'dual_gap':float(est.dual_gap_),'solver':'sklearn ElasticNet with cached Discovery Gram'}
  if candidate['learner']=='POST':
   support=abs(coef)>cfg['zero_tolerance'];coef=ridge_coef(gram,xty,cfg['ridge_alpha'],support);cost=np.ones(len(coef))
 rawcoef=coef/(sd*cost);intercept=b-float(mu@rawcoef)
 active=abs(rawcoef)>cfg['zero_tolerance']
 rr=[r for i,r in enumerate(rules) if active[i]];cc=rawcoef[active];raw=z[:,active]@cc+intercept
 center=float(raw.mean());scale=float(raw.std());scale=scale if scale>1e-12 else 1.
 return {'rules':rr,'coefficients':cc.tolist(),'intercept':intercept,'center':center,'scale':scale,'threshold':threshold(y,(raw-center)/scale),'candidate':candidate,'fit_metadata':metadata,'score_is_probability':False,'target':'teacher clipped probability logit','zero_tolerance':cfg['zero_tolerance']}
def predict(model,x):
 m=matches(x,model['rules']);raw=m@np.asarray(model['coefficients'])+model['intercept'];s=(raw-model['center'])/model['scale']
 return {'raw_score':raw,'score':s,'pred':(s>=model['threshold']).astype(np.uint8),'covered':m.any(1).astype(np.uint8),'active_count':m.sum(1)},m
def save_model(model,folder,features,xcheck):
 folder.mkdir(parents=True,exist_ok=True);write(folder/'model.json',model)
 reloaded=read(folder/'model.json');a,_=predict(model,xcheck);b,_=predict(reloaded,xcheck)
 check(np.array_equal(a['pred'],b['pred']) and np.max(abs(a['raw_score']-b['raw_score']))<=1e-10,'Model export mismatch')
 rows=[]
 for r,c in zip(model['rules'],model['coefficients']):
  rows.append({'signature':key(r),'readable_rule':readable(r,features),'input_dtype':r['input_dtype'],'coefficient':c,'standardized_coefficient':c/model['scale'],'variables':length(r),'finite_boundaries':boundaries(r),'unit':'frozen source input scale; units unverified'})
 pd.DataFrame(rows,columns=['signature','readable_rule','input_dtype','coefficient','standardized_coefficient','variables','finite_boundaries','unit']).to_csv(folder/'rules.csv',index=False)
 write(folder/'EXPORT_CHECK.json',{'max_raw_difference':float(np.max(abs(a['raw_score']-b['raw_score']))),'class_equal':True})
def complexity(model):
 rr=model['rules']
 return {'rule_count':len(rr),'total_conditions':sum(boundaries(r) for r in rr),'average_rule_length':float(np.mean([boundaries(r) for r in rr])) if rr else 0.,'average_rule_variables':float(np.mean([length(r) for r in rr])) if rr else 0.,'nonzero_linear_terms':0}

