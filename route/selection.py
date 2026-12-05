import numpy as np,pandas as pd
from .common import check
def oof_budget_ok(seed_metrics,c,cfg):
 b=cfg['budgets'][c['budget']]
 return bool((seed_metrics.mean_active_rules<=b['mean']+1e-12).all() and (seed_metrics.p90_active_rules<=b['max_active']+1e-12).all() and (seed_metrics.maximum_member_rules<=b['max_rules']).all())
def fidelity_pass(block,reference,cfg,require_reduction=True):
 checks={}
 for seed,r in reference.set_index('seed').iterrows():
  a=block[block.seed==seed].iloc[0]
  for m,loss in cfg['margins'].items():checks[f'{seed}:{m}']=bool(a[m]>=r[m]-loss-1e-12)
  if require_reduction:
   checks[f'{seed}:activation_reduction']=bool(a.mean_active_rules<=r.mean_active_rules*(1-cfg['minimum_activation_reduction'])+1e-12)
   checks[f'{seed}:p90']=bool(a.p90_active_rules<=r.p90_active_rules+1e-12)
 return all(checks.values()),checks
def best_auc(search,ids,cfg):
 rows=search[search.candidate.isin(ids)]
 check(len(rows)>0,'No fixed candidate for selection')
 high=rows.fidelity_auc.max();rows=rows[high-rows.fidelity_auc<=cfg['tie_tolerance']]
 return str(rows.sort_values(['fraud_fidelity_f1','fidelity_macro_f1','mean_active_rules','total_conditions','candidate'],ascending=[False,False,True,True,True]).iloc[0].candidate)
def choose(search,seedrows,reference,candidates,cfg):
 from .candidates import family
 record=[];eligible=[];passed=[]
 for c in candidates:
  block=seedrows[seedrows.candidate==c['id']]
  budget=oof_budget_ok(block,c,cfg);ok,details=fidelity_pass(block,reference,cfg)
  if budget:eligible.append(c['id'])
  if budget and ok and (block.maximum_member_rules>0).all():passed.append(c['id'])
  record.append({'candidate':c['id'],'budget_pass':budget,'reference_fidelity_and_reduction_pass':ok,'checks':details})
 aliases={}
 for fam in sorted({family(c) for c in candidates}):
  allowed=[c['id'] for c in candidates if family(c)==fam and c['id'] in eligible]
  aliases[fam]=best_auc(search,allowed,cfg) if allowed else None
 if passed:
  selected=str(search[search.candidate.isin(passed)].sort_values(['mean_active_rules','rule_count','total_conditions','fidelity_auc','candidate'],ascending=[True,True,True,False,True]).iloc[0].candidate)
  status='BUDGET_AND_REFERENCE_TARGET_PASSED_ON_DEVELOPMENT'
 elif eligible:
  selected=best_auc(search,eligible,cfg);status='BUDGET_PASSED_REFERENCE_TARGET_NOT_PASSED'
 else:
  selected=best_auc(search,[c['id'] for c in candidates],cfg);status='OOF_BUDGET_NOT_PASSED_HARD_TRAINING_BUDGET_PRESERVED'
 aliases['BUDGET_SELECTED']=selected
 # Fixed alpha10/uniform/B20 mechanism contrasts, not independently retuned.
 for method in ['JOINT_COST','JOINT_GAIN']:
  aliases['FIXED_'+method+'_B20']=next(c['id'] for c in candidates if c['method']==method and c['pool']=='TREE_L3' and c['budget']=='B20' and c['balance']=='uniform' and c['alpha']==10)
 return {'aliases':aliases,'status':status,'candidate_checks':record,'oof_budget_eligible':eligible,'reference_passed_candidates':passed,'evaluation_used':False}

