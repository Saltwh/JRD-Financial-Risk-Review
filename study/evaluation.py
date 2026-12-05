import numpy as np,pandas as pd
from route.data import load_frame,load_teacher,preprocess
from route.metrics import audit
from route.evaluation import criteria
from route.ranked_metrics import RankedMetricCache
from route.models import complexity
from .common import *
from .grid import metrics

def mean_std(table,path):
    columns=[c for c in table.select_dtypes(include=np.number) if c not in ['seed','split']]
    result=table.groupby('method')[columns].agg(['mean','std'])
    result.columns=['__'.join(c) for c in result.columns]
    result=result.join(table.groupby('method').fold.nunique().rename('n_valid_windows'))
    result.reset_index().to_csv(path,index=False)

def evaluate(dataset,cfg,run):
    verify(run,read(run/'ALL_MODELS_FROZEN.json')['files'])
    out=run/'evaluation';out.mkdir(exist_ok=True)
    if completed(out):log(run,'Evaluation verified resume');return
    rows=[];utility=[]
    for fold in dataset['folds']:
        fid=fold['id'];dest=out/fid
        if completed(dest):
            rows+=pd.read_csv(dest/'metrics.csv').to_dict('records')
            utility+=pd.read_csv(dest/'audit.csv').to_dict('records');continue
        folder=ROOT/fold['input_dir'];dev=run/fid/'development'
        log(run,fid+' Evaluation opened after freeze barrier')
        frame=load_frame(folder,'evaluation',dataset['features'],True)
        if cfg['mode']=='smoke':frame=frame.head(cfg['smoke']['evaluation_rows']).copy()
        teacher,cut,prep=load_teacher(folder,dataset['features'])
        x=preprocess(frame[dataset['features']],prep);p=teacher.predict_proba(x)[:,1];y=(p>=cut).astype(int)
        paired=dict(row_id=frame.row_id.to_numpy(dtype=str),group_id=frame.group_id.to_numpy(dtype=str),
                    time=frame.time.to_numpy(),y_true=frame.y_true.to_numpy(),p_teacher=p,y_teacher=y)
        records=[];audits=[]
        for name in read(dev/'SELECTION.json')['frozen_methods']:
            model=read(dev/'models'/name/'model.json');a,m=predict(model,x.to_numpy())
            for k,v in a.items():paired[name+'__'+k]=v
            records.append(dict(dataset=dataset['dataset_id'],fold=fid,method=name,origin='new_frozen',
                 candidate=model.get('candidate',{}).get('id',name),**metrics(y,a,p),**complexity(model)))
            audits.append(dict(dataset=dataset['dataset_id'],fold=fid,method=name,**audit(frame.y_true.to_numpy(),y,a)))
        audits.append(dict(dataset=dataset['dataset_id'],fold=fid,method='XGBOOST_TEACHER',
                           **audit(frame.y_true.to_numpy(),y,dict(score=p,pred=y,covered=np.ones(len(y))))))
        dest.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(records).to_csv(dest/'metrics.csv',index=False)
        pd.DataFrame(audits).to_csv(dest/'audit.csv',index=False)
        pd.DataFrame(paired).to_csv(dest/'paired_predictions.csv',index=False,float_format='%.17g')
        np.savez_compressed(dest/'paired_predictions.npz',**paired)
        write(dest/'ROLE_AUDIT.json',dict(evaluation_loaded_after_freeze=True,teacher_threshold=cut,
            temporal_ordering=dataset.get('temporal_ordering'),outer_company_isolation=dataset.get('outer_group_isolation'),
            teacher_positive_records=int(y.sum()),rows=len(y),smoke=cfg['mode']=='smoke'))
        finish(dest,mode=cfg['mode']);rows+=records;utility+=audits
    fd=pd.DataFrame(rows);ad=pd.DataFrame(utility)
    fd.to_csv(out/'fidelity_complexity_by_fold.csv',index=False)
    ad.to_csv(out/'audit_utility_by_fold.csv',index=False)
    mean_std(fd,out/'fidelity_complexity_mean_std.csv');mean_std(ad,out/'audit_utility_mean_std.csv')
    comparisons=[]
    for name in cfg['selectors']:
        comparisons+=criteria(fd,name,'RULEFIT_REBUILT',cfg)
    write(out/'ENGINEERING_CRITERIA.json',dict(records=comparisons,meaning='predeclared engineering tolerance, not statistical noninferiority',
          reference='same-fold rebuilt pure-rule RuleFit',smoke_only=cfg['mode']=='smoke'))
    budgetrows=[]
    for fold in dataset['folds']:
        fid=fold['id']
        with np.load(out/fid/'paired_predictions.npz',allow_pickle=False) as z:
            for name in cfg['selectors']:
                model=read(run/fid/'development/models'/name/'model.json')
                b=cfg['budgets'][model['candidate']['budget']];hits=z[name+'__active_count']
                row=fd[(fd.fold==fid)&(fd.method==name)].iloc[0]
                gates=dict(rules=row.rule_count<=b['max_rules'],mean=hits.mean()<=b['mean']+1e-12,
                           p90=np.quantile(hits,.9)<=b['max_active']+1e-12)
                budgetrows.append(dict(fold=fid,method=name,budget=model['candidate']['budget'],checks=gates,passed=all(gates.values()),
                    per_record_limit_exceedance_fraction=float(np.mean(hits>b['max_active'])),max_active=int(hits.max()),
                    per_record_training_bound_not_guaranteed_on_evaluation=True))
    write(out/'ABSOLUTE_BUDGET_CHECKS.json',budgetrows)
    finish(out,mode=cfg['mode'])

def bootstrap(dataset,cfg,run):
    dest=run/'statistics';dest.mkdir(exist_ok=True)
    if completed(dest):return
    frames={f['id']:dict(np.load(run/'evaluation'/f['id']/'paired_predictions.npz',allow_pickle=False)) for f in dataset['folds']}
    pairs=[('selector','WORST_SEED','LOW_ACT'),('rulefit','WORST_SEED','RULEFIT_REBUILT'),
      ('source','TREE_L2_JOINT_COST_uniform_B10_a10','CEGA_L2_JOINT_COST_uniform_B10_a10'),
      ('support','TREE_L2_JOINT_COST_uniform_B10_a10','TREE_L2_MARGINAL_uniform_B10_a10')]
    entities=np.unique(np.concatenate([f['group_id'].astype(str) for f in frames.values()]))
    codes={k:np.searchsorted(entities,f['group_id'].astype(str)) for k,f in frames.items()}
    methods=sorted({m for _,a,b in pairs for m in [a,b]})
    caches={k:{m:RankedMetricCache(f[m+'__score'],np.zeros(len(f['y_teacher'])),f['y_teacher'],f[m+'__pred'],f[m+'__covered']) for m in methods} for k,f in frames.items()}
    fields=['fidelity_auc','fraud_fidelity_f1','fidelity_macro_f1','agreement','mean_active_rules']
    def values(weights):
        result={}
        for k,f in frames.items():
            w=weights[codes[k]];n=w.sum();result[k]={}
            for m,cache in caches[k].items():
                v=cache.compute(w)
                result[k][m]={q:float('nan') for q in fields} if v is None else dict(
                    fidelity_auc=v['fidelity_auc'],fraud_fidelity_f1=v['fraud_fidelity_f1'],
                    fidelity_macro_f1=v['macro_f1'],agreement=float(w@(f[m+'__pred']==f['y_teacher'])/n),
                    mean_active_rules=float(w@f[m+'__active_count']/n))
        return result
    def delta(v,a,b,q):
        return float(np.mean([r[a][q]-r[b][q] for r in v.values()]))
    observed=values(np.ones(len(entities)));rng=np.random.default_rng(cfg['bootstrap_seed']);raw=[]
    for i in range(cfg['bootstrap_replicates']):
        v=values(rng.multinomial(len(entities),np.full(len(entities),1/len(entities))))
        raw.append({pair+'__'+q:delta(v,a,b,q) for pair,a,b in pairs for q in fields})
        if (i+1)%100==0:log(run,f'Bootstrap {i+1}/{cfg["bootstrap_replicates"]}')
    table=pd.DataFrame(raw);rows=[]
    for pair,a,b in pairs:
        for q in fields:
            valid=table[pair+'__'+q].dropna();tail=.05/(2*len(pairs))
            rows.append(dict(comparison=pair,first=a,second=b,metric=q,difference=delta(observed,a,b,q),
                 ci95_low=valid.quantile(.025),ci95_high=valid.quantile(.975),
                 auc_family_low=valid.quantile(tail) if q=='fidelity_auc' else np.nan,
                 auc_family_high=valid.quantile(1-tail) if q=='fidelity_auc' else np.nan,
                 requested_replicates=cfg['bootstrap_replicates'],valid_replicates=len(valid),
                 scope='paired company bootstrap; fixed teachers and rules; no retraining or reselection'))
    table.to_csv(dest/'bootstrap_replicates.csv',index=False)
    pd.DataFrame(rows).to_csv(dest/'paired_fidelity_ci.csv',index=False)
    finish(dest,mode=cfg['mode'])

