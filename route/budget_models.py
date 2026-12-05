import numpy as np,pandas as pd,warnings
from sklearn.linear_model import ElasticNet
from sklearn.exceptions import ConvergenceWarning
from .common import *
from .rules import *
from .models import threshold,ridge_coef,predict
from .budget_algorithms import budget_greedy,prepare_stats
def fits_budget(selected,z,budget):
 hits=z[:,selected].sum(1) if selected else np.zeros(len(z))
 return len(selected)<=budget['max_rules'] and hits.mean()<=budget['mean']+1e-10 and hits.max()<=budget['max_active']
def pack(order,z,budget):
 selected=[];hits=np.zeros(len(z));cost=z.mean(0);total=0.
 for j in order:
  if len(selected)>=budget['max_rules']:break
  if total+cost[j]>budget['mean']+1e-10:continue
  if np.any(hits+z[:,j]>budget['max_active']):continue
  selected.append(int(j));hits+=z[:,j];total+=cost[j]
 return selected
def sparse_screen(stats,cfg,fraction):
 cost=1+cfg['activation_gamma']*stats['activation_cost'];q=stats['q']/cost
 w=np.sqrt(stats['weights']);design=np.asfortranarray(q*w[:,None])
 # Weighted centered teacher target is supplied in prepare_stats extension by caller.
 target=stats['target_centered']*w
 gram=stats['gram']/(cost[:,None]*cost[None,:]);amax=float(np.max(abs(stats['xty']/cost))/len(target)/cfg['enet_l1_ratio']);alpha=max(amax*fraction,1e-12)
 with warnings.catch_warnings():
  warnings.simplefilter('error',ConvergenceWarning)
  en=ElasticNet(alpha=alpha,l1_ratio=cfg['enet_l1_ratio'],fit_intercept=False,precompute=gram,tol=cfg['convergence_tol'],max_iter=cfg['max_iter']).fit(design,target)
 beta=en.coef_/cost
 return beta,{'alpha':alpha,'alpha_max':amax,'iterations':int(en.n_iter_),'dual_gap':float(en.dual_gap_)}
def make(z,target,teacher_y,rules,c,stats,cfg,enet_cache):
 budget=cfg['budgets'][c['budget']];method=c['method'];p=z.shape[1];boundary=np.array([boundaries(r) for r in rules])
 trace=[];enbeta=None;enmeta={}
 if method in ['JOINT_COST','JOINT_GAIN']:
  selected,trace=budget_greedy(stats,z,budget['mean'],budget['max_rules'],budget['max_active'],c['alpha'],mode='cost' if method=='JOINT_COST' else 'gain',boundaries=boundary,min_relative_gain=cfg['min_relative_gain'],boundary_cost=cfg['boundary_cost'])
 elif method=='MARGINAL':
  g=stats['xty']**2/(np.diag(stats['gram'])+c['alpha'])
  order=np.lexsort((np.arange(p),-g));selected=pack(order,z,budget)
  trace=[{'rule_index':j,'marginal_gain':float(g[j])} for j in selected]
 else:
  fraction=c['fraction']
  if fraction not in enet_cache:enet_cache[fraction]=sparse_screen(stats,cfg,fraction)
  enbeta,enmeta=enet_cache[fraction]
  strength=abs(enbeta/stats['sd'])*stats['activation_cost']
  order=np.lexsort((np.arange(p),-strength));order=[j for j in order if abs(enbeta[j])>cfg['zero_tolerance']]
  selected=pack(order,z,budget);trace=[{'rule_index':j,'discovery_mean_abs_contribution':float(strength[j])} for j in selected]
 check(fits_budget(selected,z,budget),'Discovery hard explanation budget failed')
 support=np.zeros(p,bool);support[selected]=True
 beta=np.where(support,enbeta,0.) if method=='EN_PROJECT' else ridge_coef(stats['gram'],stats['xty'],c['alpha'],support)
 rawcoef=beta/stats['sd'];intercept=stats['target_mean']-float(stats['mu']@rawcoef)
 active=abs(rawcoef)>cfg['zero_tolerance'];rr=[r for j,r in enumerate(rules) if active[j]];coeff=rawcoef[active];raw=z[:,active]@coeff+intercept
 center=float(raw.mean());scale=float(raw.std());scale=scale if scale>=1e-12 else 1.
 model={'rules':rr,'coefficients':coeff.tolist(),'intercept':intercept,'center':center,'scale':scale,'threshold':threshold(teacher_y,(raw-center)/scale),'candidate':c,'fit_metadata':{'target_balance':c['balance'],'selected_support_count':len(selected),'training_mean_selected_hits':float(z[:,selected].sum(1).mean()) if selected else 0.,'training_max_selected_hits':int(z[:,selected].sum(1).max()) if selected else 0,**enmeta},'score_is_probability':False,'target':'teacher clipped probability logit'}
 return model,trace


