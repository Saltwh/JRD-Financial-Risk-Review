import itertools
import numpy as np,pandas as pd
from .common import *
from .data import development
from .rules import *
from .models import predict,save_model,complexity,threshold,logit
from .metrics import fidelity
from .budget_algorithms import prepare_stats,deduplicate
from .budget_models import make
from .selection import choose
from .candidates import family
def references(folder,ids,p,y,cfg,mode):
 with np.load(folder/'development_references.npz',allow_pickle=False) as z:
  rows={v:i for i,v in enumerate(z['row_id'].astype(str))}
  idx=np.array([rows[v] for v in ids.row_id]);oldseeds=z['seeds'].tolist()
  check(np.max(abs(z['p_teacher'][idx]-p))<=1e-12 and np.array_equal(z['y_teacher'][idx],y),'Reference OOF teacher identity changed')
  frames=[]
  for ref in ['REFERENCE_RULEFIT_RULES','REFERENCE_V8_SELECTED']:
   for seed in cfg['seeds']:
    a={k:z[ref+'__'+k][oldseeds.index(seed),idx] for k in ['raw_score','score','pred','covered','active_count']}
    frames.append({'method':ref,'seed':seed,**fidelity(y,a,p,logit(p))})
 return pd.DataFrame(frames)
def prepare_pool(folder,member,pool,x,out,cfg,mode):
 if completed(out):return read(out/'pool.json'),matches(x,read(out/'pool.json')).astype(float)
 source=folder/'pools'/('full' if mode=='smoke' else member)/pool/'pool.json'
 rr=read(source)
 if mode=='smoke':rr=rr[:cfg['smoke']['max_pool']]
 z=matches(x,rr);keep,mapping=deduplicate(z,rr)
 check(len(keep)>0,'No nonconstant Discovery candidates after empirical dedup')
 rules=[rr[j] for j in keep];z=z[:,keep].astype(float)
 write(out/'pool.json',rules);write(out/'empirical_redundancy_mapping.json',mapping)
 write(out/'POOL_AUDIT.json',{'source':str(source.relative_to(ROOT)),'source_sha256':sha(source),'raw_count':len(rr),'representatives':len(rules),'empirical_removed':len(rr)-len(rules),'not_logically_equivalent_claim':True,'selection_uses_validation':False,'smoke_pool_not_original_discovery':mode=='smoke'})
 finish(out)
 return rules,z
def fit_set(folder,member,x,t,y,cfg,candidates,dest,features,run,mode):
 for pool in ['TREE_L3','TREE_L2']:
  rr,z=prepare_pool(folder,member,pool,x,dest/'pools'/pool,cfg,mode)
  for balance in ['uniform','balanced']:
   relevant=[c for c in candidates if c['pool']==pool and c['balance']==balance]
   pending=[c for c in relevant if not completed(dest/'candidates'/c['id'])]
   if not pending:continue
   stats=prepare_stats(z,t,y,balance);stats['target_centered']=t-stats['target_mean'];enet_cache={}
   for c in pending:
    log(run,f'{member} {c["id"]}')
    out=dest/'candidates'/c['id'];model,trace=make(z,t,y,rr,c,stats,cfg,enet_cache)
    save_model(model,out/'model',features,x[:min(100,len(x))])
    pd.DataFrame(trace).to_csv(out/'selection_trace.csv',index=False)
    write(out/'TRAINING_BUDGET.json',{'budget':cfg['budgets'][c['budget']],'fit_metadata':model['fit_metadata'],'actual_rules':len(model['rules']),'training_budget_passed':True,'empirical_pool_size':len(rr)})
    finish(out)
def fold_development(dataset,fold,cfg,run,mode):
 out=run/fold['id']/'development';out.mkdir(parents=True,exist_ok=True)
 if completed(out):log(run,fold['id']+' Development verified resume');return
 folder,ids,x,p,y,plans,teacher,cut,prep=development(dataset,fold,cfg,mode)
 cs=config_candidates(cfg);target=logit(p)
 ref=references(folder,ids,p,y,cfg,mode);ref.to_csv(out/'REFERENCE_SEED_OOF_METRICS.csv',index=False)
 ids[['row_id','group_id','time']].to_csv(out/'development_ids.csv',index=False);write(out/'plans.json',plans)
 write(out/'DATA_AUDIT.json',{'rows':len(ids),'plans':len(plans),'outcomes_read':False,'evaluation_features_read':False,'teacher_frozen':True,'smoke_cached_reference_is_interface_only':mode=='smoke'})
 for plan in plans:
  tr=np.array(plan['train_indices']);va=np.array(plan['validation_indices']);label=f"seed{plan['seed']}_split{plan['split']}"
  dest=out/'members'/label
  fit_set(folder,label,x.iloc[tr].to_numpy(),target[tr],y[tr],cfg,cs,dest,dataset['features'],run,mode)
  for c in cs:
   result=dest/'predictions'/c['id']
   if completed(result):continue
   model=read(dest/'candidates'/c['id']/'model/model.json');a,m=predict(model,x.iloc[va].to_numpy())
   result.mkdir(parents=True,exist_ok=True)
   np.savez_compressed(result/'predictions.npz',row_index=va,**a)
   write(result/'metrics.json',{'candidate':c['id'],'family':family(c),'seed':plan['seed'],'split':plan['split'],**fidelity(y[va],a,p[va],target[va]),**complexity(model)})
   finish(result)
 memberrows=[];seedrows=[];oof={}
 for c in cs:
  arrays={k:np.full((len(cfg['seeds']),len(x)),np.nan) for k in ['raw_score','score','pred','covered','active_count']}
  local=[]
  for plan in plans:
   label=f"seed{plan['seed']}_split{plan['split']}";dest=out/'members'/label/'predictions'/c['id'];r=read(dest/'metrics.json');memberrows.append(r);local.append(r)
   with np.load(dest/'predictions.npz') as z:
    va=np.array(plan['validation_indices']);check(np.array_equal(z['row_index'],va),'OOF cached Validation indices changed')
    for k in arrays:arrays[k][cfg['seeds'].index(plan['seed']),va]=z[k]
  check(all(np.isfinite(v).all() for v in arrays.values()),'Incomplete OOF candidate '+c['id'])
  (out/'oof').mkdir(exist_ok=True);np.savez_compressed(out/'oof'/(c['id']+'.npz'),**arrays)
  for i,seed in enumerate(cfg['seeds']):
   block=[r for r in local if r['seed']==seed]
   seedrows.append({'candidate':c['id'],'family':family(c),'seed':seed,'maximum_member_rules':max(r['rule_count'] for r in block),**fidelity(y,{k:v[i] for k,v in arrays.items()},p,target)})
  oof[c['id']]=arrays
 md=pd.DataFrame(memberrows);sd=pd.DataFrame(seedrows);md.to_csv(out/'member_metrics.csv',index=False);sd.to_csv(out/'seed_oof_metrics.csv',index=False)
 search=sd.groupby(['candidate','family'],as_index=False).mean(numeric_only=True).drop(columns='seed')
 search=search.join(md.groupby('candidate')[['rule_count','total_conditions']].mean(),on='candidate');search.to_csv(out/'development_search.csv',index=False)
 select=choose(search,sd,ref[ref.method=='REFERENCE_RULEFIT_RULES'],cs,cfg)
 select['thresholds']={c['id']:threshold(y,oof[c['id']]['score'].mean(0)) for c in cs};write(out/'SELECTION.json',select)
 # All fixed grid models frozen, using full-Development candidate cache only here.
 fit_set(folder,'full',x.to_numpy(),target,y,cfg,cs,out/'full_fits',dataset['features'],run,mode)
 for c in cs:
  model=read(out/'full_fits/candidates'/c['id']/'model/model.json');model['threshold']=select['thresholds'][c['id']]
  save_model(model,out/'frozen_grid'/c['id'],dataset['features'],x.to_numpy()[:200])
 for name,cid in select['aliases'].items():
  if cid is None:continue
  model=read(out/'frozen_grid'/cid/'model.json');save_model(model,out/'models'/name,dataset['features'],x.to_numpy()[:200])
 contrib=[];pairrows=[]
 for alias,cid in select['aliases'].items():
  if cid is None:continue
  signatures_by_member={}
  for plan in plans:
   label=f"seed{plan['seed']}_split{plan['split']}";model=read(out/'members'/label/'candidates'/cid/'model/model.json');va=np.array(plan['validation_indices'])
   a,m=predict(model,x.iloc[va].to_numpy());signatures_by_member[label]=signatures(model['rules'])
   for j,(r,co) in enumerate(zip(model['rules'],model['coefficients'])):
    contrib.append({'method':alias,'member':label,'signature':key(r),'standardized_coefficient':co/model['scale'],'validation_mean_abs_contribution':float(np.mean(m[:,j]*abs(co/model['scale'])))})
  for a,b in itertools.combinations(signatures_by_member,2):
   for i,scope in enumerate(['exact','pattern']):
    aa=signatures_by_member[a][i];bb=signatures_by_member[b][i]
    pairrows.append({'method':alias,'first':a,'second':b,'scope':scope,'jaccard':len(aa&bb)/len(aa|bb) if aa|bb else 1.})
 pd.DataFrame(contrib).to_csv(out/'contribution_members.csv',index=False);pd.DataFrame(pairrows).to_csv(out/'stability_pairs.csv',index=False)
 model=read(out/'models/BUDGET_SELECTED/model.json');idx=ids.sort_values('row_id',kind='stable').head(5).index
 a,m=predict(model,x.iloc[idx].to_numpy());cards=[]
 for i,j in enumerate(idx):
  value=m[i]*np.asarray(model['coefficients']);order=[int(v) for v in np.argsort(-abs(value),kind='stable') if m[i,v]]
  for k in [3,5,10,20]:
   keep=order[:k];s=float(value[keep].sum());res=float(value.sum()-s)
   check(abs(model['intercept']+s+res-a['raw_score'][i])<1e-9,'Rule card full prediction changed')
   cards.append({'row_id':str(ids.row_id.iloc[j]),'K':k,'displayed':[{'rule':readable(model['rules'][q],dataset['features']),'contribution':float(value[q])} for q in keep],'intercept':model['intercept'],'residual':res,'full_raw':float(a['raw_score'][i]),'full_prediction':int(a['pred'][i]),'display_changes_prediction':False,'units':'frozen input scale; units unverified'})
 write(out/'RULE_CARDS.json',cards)
 write(out/'FROZEN.json',{'models':inventory(out/'models'),'grid':inventory(out/'frozen_grid'),'selection_sha256':sha(out/'SELECTION.json'),'evaluation_used':False})
 finish(out,mode=mode);log(run,fold['id']+' Budgeted models frozen')


