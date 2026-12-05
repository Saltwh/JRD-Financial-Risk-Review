import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from route.data import load_teacher,load_frame,preprocess,plan_audit
from .common import *

def attach_rows(x,ids):
    x=x.copy()
    x.attrs['row_ids']=[str(v) for v in ids.row_id]
    return x

def subset(ids,x,p,y,indices):
    indices=np.asarray(indices,int)
    return ids.iloc[indices].copy(),attach_rows(x.iloc[indices],ids.iloc[indices]),p[indices],y[indices]

def new_plans(x,y,groups,seeds,n_splits):
    plans=[]
    for seed in seeds:
        splitter=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=int(seed))
        for split,(tr,va) in enumerate(splitter.split(x,y,groups)):
            plans.append(dict(seed=int(seed),split=split,train_indices=tr.tolist(),validation_indices=va.tolist()))
    plan_audit(plans,np.asarray(groups),np.asarray(y),list(seeds))
    return plans

def load_development(dataset,fold,cfg,mode):
    folder=ROOT/fold['input_dir'];features=dataset['features']
    ids=load_frame(folder,'development',features,False)
    teacher,cut,prep=load_teacher(folder,features)
    x=preprocess(ids[features],prep);p=teacher.predict_proba(x)[:,1]
    with np.load(folder/'development_teacher.npz',allow_pickle=False) as z:
        check(np.max(abs(p-z['p']))<=1e-7 and np.array_equal(p>=cut,z['y']),'Frozen teacher identity changed')
        p=z['p'].copy()
    y=(p>=cut).astype(int)
    plans=read(folder/'company_plans.json')
    if mode=='smoke':
        g=ids.group_id.to_numpy();positive=sorted(set(g[y==1]))[:cfg['smoke']['positive_groups']]
        negative=[v for v in sorted(set(g)) if v not in set(positive) and not np.any(y[g==v])][:cfg['smoke']['other_groups']]
        chosen=[]
        for group in positive+negative:
            ix=np.flatnonzero(g==group)
            order=sorted(ix,key=lambda i:(-int(y[i]),str(ids.row_id.iloc[i])))
            chosen.extend(order[:cfg['smoke']['max_rows_per_group']])
        chosen=np.asarray(sorted(chosen),int)
        ids,x,p,y=subset(ids,x,p,y,chosen)
        plans=new_plans(x,y,ids.group_id.to_numpy(),cfg['seeds'],cfg['group_folds'])
    else:
        plan_audit(plans,ids.group_id.to_numpy(),y,cfg['seeds'])
    return folder,ids,attach_rows(x,ids),p,y,plans,teacher,cut,prep

def assert_role_ids(dataset,folder,ids):
    # Only role metadata, never Evaluation financial features/outcomes.
    ev=pd.read_csv(folder/'evaluation.csv',usecols=['row_id','group_id','time'],dtype={'row_id':str,'group_id':str})
    check(not set(ids.row_id)&set(ev.row_id),'Development/Evaluation row overlap')
    if dataset.get('temporal_ordering'):check(ids.time.max()<ev.time.min(),'Temporal ordering changed')
    if dataset.get('outer_group_isolation'):check(not set(ids.group_id)&set(ev.group_id),'Outer entity overlap')

