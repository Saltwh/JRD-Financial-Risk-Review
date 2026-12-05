import numpy as np,pandas as pd
from .common import *
from .data import load_frame,load_teacher,preprocess
from .models import *
from .metrics import *
def mean_std(df,path):
 cols=[c for c in df.select_dtypes(include=np.number) if c not in ['seed','split']]
 s=df.groupby('method')[cols].agg(['mean','std']);s.columns=['__'.join(k) for k in s.columns];s=s.join(df.groupby('method').fold.nunique().rename('n_valid_windows'));s.reset_index().to_csv(path,index=False)
def criteria(rows,new,ref,cfg):
 records=[]
 for fold,b in rows.groupby('fold'):
  a=b[b.method==new].iloc[0];r=b[b.method==ref].iloc[0]
  checks={m:bool(a[m]>=r[m]-d-1e-12) for m,d in cfg['margins'].items()}
  ratio=1-a.mean_active_rules/r.mean_active_rules if r.mean_active_rules>0 else None
  checks['activation_reduction']=bool(ratio is not None and ratio>=cfg['minimum_activation_reduction']-1e-12)
  checks['p90_no_increase']=bool(a.p90_active_rules<=r.p90_active_rules+1e-12)
  records.append({'fold':fold,'method':new,'reference':ref,'activation_reduction':ratio,'checks':checks,'passed':all(checks.values())})
 return records
def evaluate(dataset,cfg,run,mode):
 verify(run,read(run/'ALL_MODELS_FROZEN.json')['files'])
 out=run/'evaluation';out.mkdir(exist_ok=True)
 if completed(out):log(run,'Evaluation verified resume');return
 records=[];utility=[];gridrecords=[]
 for fold in dataset['folds']:
  fid=fold['id'];dest=out/fid;dest.mkdir(exist_ok=True);folder=ROOT/fold['input_dir'];dev=run/fid/'development'
  if completed(dest):
   records+=pd.read_csv(dest/'metrics.csv').to_dict('records');utility+=pd.read_csv(dest/'audit.csv').to_dict('records');gridrecords+=pd.read_csv(dest/'frontier.csv').to_dict('records');continue
  log(run,fid+' Evaluation opened after global freeze')
  frame=load_frame(folder,'evaluation',dataset['features'],True);teacher,cut,prep=load_teacher(folder,dataset['features'])
  if mode=='smoke':frame=frame.head(400).copy()
  x=preprocess(frame[dataset['features']],prep);p=teacher.predict_proba(x)[:,1];y=(p>=cut).astype(int);target=logit(p)
  check(set(y)=={0,1},'Evaluation subset lacks teacher class; no silent seed/window change')
  paired={'row_id':frame.row_id.to_numpy(dtype=str),'group_id':frame.group_id.to_numpy(dtype=str),'time':frame.time.to_numpy(),'y_true':frame.y_true.to_numpy(),'p_teacher':p,'y_teacher':y}
  rr=[];aa=[];gg=[]
  aliases=read(dev/'SELECTION.json')['aliases']
  for alias,cid in aliases.items():
   if cid is None:continue
   model=read(dev/'models'/alias/'model.json');a,m=predict(model,x.to_numpy())
   for k,v in a.items():paired[alias+'__'+k]=v
   rr.append({'fold':fid,'method':alias,'origin':'new_selected','selected_candidate':cid,**fidelity(y,a,p,target),**complexity(model)})
   aa.append({'fold':fid,'method':alias,**audit(frame.y_true,y,a)})
  # Reference predictions are imported, never used during Development.
  oldtable=pd.read_csv(ROOT/'references'/dataset['dataset_id']/'fidelity_complexity_by_fold.csv')
  with np.load(folder/'reference_evaluation.npz') as z:
   n=len(frame);check(np.array_equal(z['row_id'][:n].astype(str),frame.row_id.to_numpy()),'Old Evaluation reference row identity mismatch')
   check(np.max(abs(z['p_blackbox'][:n]-p))<=1e-7 and np.array_equal(z['y_blackbox'][:n],y),'Frozen Evaluation teacher reference mismatch')
   for old in cfg['old_references']:
    name='REFERENCE_'+old;a={k:z[old+'__'+k][:n] for k in ['raw_score','score','pred','covered','active_count']}
    for k,v in a.items():paired[name+'__'+k]=v
    row=oldtable[(oldtable.fold==fid)&(oldtable.method==old)].iloc[0]
    structure={k:float(row[k]) for k in ['rule_count','total_conditions','average_rule_length','nonzero_linear_terms']}
    rr.append({'fold':fid,'method':name,'origin':'unchanged_historical_reference','selected_candidate':None,**fidelity(y,a,p,None if old=='CEGA_ADAPTED' else target),**structure})
    aa.append({'fold':fid,'method':name,**audit(frame.y_true,y,a)})
  aa.append({'fold':fid,'method':'XGBOOST_TEACHER',**audit(frame.y_true,y,{'score':p,'pred':y,'covered':np.ones(len(y))})})
  for c in config_candidates(cfg):
   model=read(dev/'frozen_grid'/c['id']/'model.json');a,m=predict(model,x.to_numpy())
   gg.append({'fold':fid,'candidate':c['id'],'pool':c['pool'],'learner':c['method'],'chosen_for_main':c['id'] in aliases.values(),**fidelity(y,a,p,target),**complexity(model)})
  pd.DataFrame(rr).to_csv(dest/'metrics.csv',index=False);pd.DataFrame(aa).to_csv(dest/'audit.csv',index=False);pd.DataFrame(gg).to_csv(dest/'frontier.csv',index=False)
  np.savez_compressed(dest/'paired_predictions.npz',**paired);pd.DataFrame(paired).to_csv(dest/'paired_predictions.csv',index=False,float_format='%.17g')
  finish(dest);records+=rr;utility+=aa;gridrecords+=gg
 fd=pd.DataFrame(records);ad=pd.DataFrame(utility)
 fd.to_csv(out/'fidelity_complexity_by_fold.csv',index=False);ad.to_csv(out/'audit_utility_by_fold.csv',index=False)
 mean_std(fd,out/'fidelity_complexity_mean_std.csv');mean_std(ad,out/'audit_utility_mean_std.csv')
 pd.DataFrame(gridrecords).to_csv(out/'complexity_fidelity_frontier.csv',index=False)
 checks=[]
 for ref in ['REFERENCE_V8_SELECTED','REFERENCE_RULEFIT_RULES']:checks+=criteria(fd,'BUDGET_SELECTED',ref,cfg)
 write(out/'ENGINEERING_CRITERIA.json',{'records':checks,'interpretation':'predeclared engineering tolerance, not statistical noninferiority','smoke_only':mode=='smoke'})
 absolute=[]
 for fold in dataset['folds']:
  fid=fold['id'];model=read(run/fid/'development/models/BUDGET_SELECTED/model.json');bid=model['candidate']['budget'];b=cfg['budgets'][bid]
  row=fd[(fd.fold==fid)&(fd.method=='BUDGET_SELECTED')].iloc[0]
  with np.load(out/fid/'paired_predictions.npz') as z:a=z['BUDGET_SELECTED__active_count']
  targets={'rules':bool(row.rule_count<=b['max_rules']),'mean':bool(row.mean_active_rules<=b['mean']+1e-12),'p90':bool(row.p90_active_rules<=b['max_active']+1e-12)}
  absolute.append({'fold':fid,'budget':bid,'checks':targets,'passed':all(targets.values()),'mean_active_rules':float(row.mean_active_rules),'p90_active_rules':float(row.p90_active_rules),'max_active_rules':int(a.max()),'per_record_limit_exceedance_fraction':float(np.mean(a>b['max_active']))})
 write(out/'ABSOLUTE_BUDGET_CHECKS.json',absolute)
 finish(out,mode=mode);log(run,'Evaluation complete; statistical report remains')
def bootstrap(dataset,cfg,run,mode):
 dest=run/'statistics';dest.mkdir(exist_ok=True)
 if completed(dest):return
 frames={f['id']:dict(np.load(run/'evaluation'/f['id']/'paired_predictions.npz',allow_pickle=False)) for f in dataset['folds']}
 pairs=[('external','BUDGET_SELECTED','REFERENCE_RULEFIT_RULES'),('cega','BUDGET_SELECTED','REFERENCE_V8_SELECTED'),('activation_cost','FIXED_JOINT_COST_B20','FIXED_JOINT_GAIN_B20')]
 entities=np.unique(np.concatenate([f['group_id'].astype(str) for f in frames.values()]))
 codes={k:np.searchsorted(entities,f['group_id'].astype(str)) for k,f in frames.items()}
 methods=sorted({m for _,a,b in pairs for m in [a,b]})
 caches={k:{m:RankedMetricCache(f[m+'__score'],np.zeros(len(f['y_teacher'])),f['y_teacher'],f[m+'__pred'],f[m+'__covered']) for m in methods} for k,f in frames.items()}
 metrics=['fidelity_auc','fraud_fidelity_f1','fidelity_macro_f1','agreement','mean_active_rules']
 def values(weights):
  result={}
  for k,f in frames.items():
   w=weights[codes[k]];n=w.sum();result[k]={}
   for m,cache in caches[k].items():
    v=cache.compute(w)
    if v is None:result[k][m]={q:float('nan') for q in metrics};continue
    result[k][m]={'fidelity_auc':v['fidelity_auc'],'fraud_fidelity_f1':v['fraud_fidelity_f1'],'fidelity_macro_f1':v['macro_f1'],'agreement':float(np.sum(w*(f[m+'__pred']==f['y_teacher']))/n),'mean_active_rules':float(w@f[m+'__active_count']/n)}
  return result
 def delta(v,a,b,q):return float(np.mean([r[a][q]-r[b][q] for r in v.values()]))
 observed=values(np.ones(len(entities)));rng=np.random.default_rng(cfg['bootstrap_seed']);rows=[]
 for i in range(cfg['bootstrap_replicates']):
  v=values(rng.multinomial(len(entities),np.full(len(entities),1/len(entities))))
  row={'replicate':i}
  for pair,a,b in pairs:
   for q in metrics:row[pair+'__'+q]=delta(v,a,b,q)
  rows.append(row)
  if (i+1)%100==0:log(run,f"Bootstrap {i+1}/{cfg['bootstrap_replicates']}")
 raw=pd.DataFrame(rows);summary=[]
 for pair,a,b in pairs:
  for q in metrics:
   valid=raw[pair+'__'+q].dropna();tail=.05/(2*len(pairs))
   summary.append({'comparison':pair,'first':a,'second':b,'metric':q,'difference':delta(observed,a,b,q),'ci95_low':valid.quantile(.025),'ci95_high':valid.quantile(.975),'auc_family_low':valid.quantile(tail) if q=='fidelity_auc' else np.nan,'auc_family_high':valid.quantile(1-tail) if q=='fidelity_auc' else np.nan,'valid_replicates':len(valid),'requested_replicates':cfg['bootstrap_replicates'],'scope':'fixed models; shared entity multiplicities across historical windows; no retraining'})
 raw.to_csv(dest/'bootstrap_replicates.csv',index=False);pd.DataFrame(summary).to_csv(dest/'paired_fidelity_ci.csv',index=False);finish(dest,mode=mode)




