import numpy as np,pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from .common import *
def load_teacher(folder,features):
 model=XGBClassifier();model.load_model(folder/'teacher/model.ubj');model.set_params(device='cpu',n_jobs=2)
 check(model.get_booster().feature_names==features,'Frozen teacher feature order mismatch')
 frozen=read(folder/'teacher/FROZEN.json');verify(folder/'teacher',frozen['files'])
 return model,float(frozen['threshold']),read(folder/'teacher/preprocessing.json')
def preprocess(x,prep):
 a=x.copy()
 if prep['policy']=='median':a=a.fillna(prep['medians'])
 check(np.isfinite(a.to_numpy(float)).all(),'Non-finite values under frozen preprocessing')
 return a
def load_frame(folder,role,features,truth=False):
 cols=['row_id','group_id','time']+features+(['y_true'] if truth else [])
 frame=pd.read_csv(folder/(role+'.csv'),usecols=cols,dtype={'row_id':str,'group_id':str},float_precision='round_trip')
 check(frame.row_id.is_unique and frame.row_id.notna().all(),'Bad row IDs')
 return frame
def plan_audit(plans,groups,y,seeds):
 for seed in seeds:
  visit=np.zeros(len(y),int)
  for p in plans:
   if p['seed']!=seed:continue
   tr=np.asarray(p['train_indices']);va=np.asarray(p['validation_indices'])
   check(not set(tr)&set(va) and len(tr)+len(va)==len(y),'Invalid Discovery/Validation rows')
   check(not set(groups[tr])&set(groups[va]),'Group leakage')
   check(set(y[tr])=={0,1} and set(y[va])=={0,1},'Teacher class absent in group fold')
   visit[va]+=1
  check(np.all(visit==1),'OOF coverage incomplete')
def development(dataset,fold,cfg,mode):
 folder=ROOT/fold['input_dir'];features=dataset['features']
 # Development outcome label is never loaded.
 frame=load_frame(folder,'development',features);teacher,cut,prep=load_teacher(folder,features);x=preprocess(frame[features],prep)
 p=teacher.predict_proba(x)[:,1]
 with np.load(folder/'development_teacher.npz') as z:
  check(np.max(abs(p-z['p']))<=1e-7 and np.array_equal(p>=cut,z['y']),'Frozen historical Development teacher mismatch')
  p=z['p'].copy()
 y=(p>=cut).astype(int)
 if mode=='smoke':
  # Teacher-stratified groups, deterministic engineering subset only.
  g=frame.group_id.to_numpy();positive=sorted(set(g[y==1]))[:30];other=[v for v in sorted(set(g)) if v not in positive][:100]
  choose=set(positive+other);mask=np.isin(g,list(choose))
  frame=frame.loc[mask].reset_index(drop=True);x=x.loc[mask].reset_index(drop=True);p=p[mask];y=y[mask]
  plans=[]
  for seed in cfg['seeds']:
   k=StratifiedGroupKFold(n_splits=cfg['group_folds'],shuffle=True,random_state=seed)
   for split,(tr,va) in enumerate(k.split(x,y,frame.group_id)):
    plans.append({'seed':seed,'split':split,'train_indices':tr.tolist(),'validation_indices':va.tolist()})
 else:plans=read(folder/'company_plans.json')
 plan_audit(plans,frame.group_id.to_numpy(),y,cfg['seeds'])
 # Audit Evaluation IDs/time without reading features/outcomes.
 ev=pd.read_csv(folder/'evaluation.csv',usecols=['row_id','group_id','time'],dtype={'row_id':str,'group_id':str})
 check(not set(frame.row_id)&set(ev.row_id),'Development/Evaluation row overlap')
 if dataset.get('temporal_ordering'):check(frame.time.max()<ev.time.min(),'Temporal ordering failed')
 if dataset.get('outer_group_isolation'):check(not set(frame.group_id)&set(ev.group_id),'Outer entity overlap')
 return folder,frame,x,p,y,plans,teacher,cut,prep

