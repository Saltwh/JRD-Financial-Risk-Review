import copy, datetime, itertools
import numpy as np, pandas as pd
from route.models import threshold,logit,complexity
from .common import *
from .data import load_development,new_plans,subset,assert_role_ids
from .grid import all_configs,fit_grid,metrics
from .selection import choose_both

def fit_scope(dataset,ids,x,p,y,teacher,cut,plans,cfg,out,run):
    from .reference import fit_reference
    from .evidence import write_rule_cards
    guard_training_scope(out,teacher,x,p,y,cut,cfg,plans=plans)
    if completed(out):
        log(run,'scope resume '+str(out.relative_to(run)))
        selection=read(out/'SELECTION.json')
        return selection,{m:read(out/'models'/m/'model.json') for m in selection['frozen_methods']}
    out.mkdir(parents=True,exist_ok=True);features=dataset['features']
    check('y_true' not in x.columns and 'y_true' not in ids.columns,'Truth must not enter learning scopes')
    ids[['row_id','group_id','time']].to_csv(out/'TRAIN_IDS.csv',index=False)
    write(out/'plans.json',plans)
    write(out/'SCOPE_AUDIT.json',dict(rows=len(ids),train_row_id_hash=row_hash(ids.row_id),
        group_count=ids.group_id.nunique(),outcomes_read=False,evaluation_used=False,
        reference_rebuilt_in_current_scope=True,old_screened_pools_used=False))
    ref=fit_reference(x,p,y,plans,features,cfg,out/'reference',run=run)
    primary,specs,ablation_ids=all_configs(cfg);by_id={c['id']:c for c in specs}
    member_rows=[]
    oof={c['id']:{k:np.full((len(cfg['seeds']),len(x)),np.nan) for k in FIELDS} for c in specs}
    for plan in plans:
        tr=np.asarray(plan['train_indices'],int);va=np.asarray(plan['validation_indices'],int)
        label=f"seed{plan['seed']}_split{plan['split']}"
        dest=out/'members'/label
        _,xt,pt,yt=subset(ids,x,p,y,tr)
        fitted=fit_grid(teacher,xt,pt,yt,cut,features,cfg,dest,run,configs=specs,seed=plan['seed'])
        for c in specs:
            cached=dest/'predictions'/c['id']
            if not completed(cached):
                a,m=predict(fitted[c['id']],x.iloc[va].to_numpy())
                cached.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(cached/'predictions.npz',row_index=va,**a)
                write(cached/'metrics.json',dict(candidate=c['id'],seed=plan['seed'],split=plan['split'],
                    empty_member=len(fitted[c['id']]['rules'])==0,
                    selected_support_count=fitted[c['id']]['fit_metadata']['selected_support_count'],
                    **metrics(y[va],a,p[va]),**complexity(fitted[c['id']])))
                finish(cached)
            row=read(cached/'metrics.json');member_rows.append(row)
            with np.load(cached/'predictions.npz',allow_pickle=False) as z:
                check(np.array_equal(z['row_index'],va),'OOF row identity changed')
                for k in FIELDS:oof[c['id']][k][cfg['seeds'].index(plan['seed']),va]=z[k]
    md=pd.DataFrame(member_rows);md.to_csv(out/'member_metrics.csv',index=False)
    seedrows=[]
    for c in specs:
        arrays=oof[c['id']]
        check(all(np.isfinite(a).all() for a in arrays.values()),'Incomplete OOF '+c['id'])
        (out/'oof').mkdir(exist_ok=True)
        np.savez_compressed(out/'oof'/(c['id']+'.npz'),**arrays)
        for i,s in enumerate(cfg['seeds']):
            block=md[(md.candidate==c['id'])&(md.seed==s)]
            seedrows.append(dict(candidate=c['id'],seed=s,
                maximum_member_rules=int(block.rule_count.max()),
                minimum_member_rules=int(block.rule_count.min()),
                empty_members=int(block.empty_member.sum()),
                **metrics(y,{k:v[i] for k,v in arrays.items()},p)))
    sd=pd.DataFrame(seedrows);sd.to_csv(out/'seed_oof_metrics.csv',index=False)
    search=sd.groupby('candidate',as_index=False).mean(numeric_only=True).drop(columns='seed')
    search=search.join(md.groupby('candidate')[['rule_count','total_conditions']].mean(),on='candidate')
    search.to_csv(out/'development_search.csv',index=False)
    primary_ids=[c['id'] for c in primary]
    selection=choose_both(search[search.candidate.isin(primary_ids)],
                         sd[sd.candidate.isin(primary_ids)],ref['seed_metrics'],primary,cfg)
    selection['train_row_id_hash']=row_hash(ids.row_id)
    selection['thresholds']={c['id']:threshold(y,oof[c['id']]['score'].mean(0)) for c in specs}
    names={**selection['aliases'],**{cid:cid for cid in ablation_ids}}
    needed=sorted(set(names.values()))
    # All parameters/thresholds are fixed from this scope's training OOF.
    final=fit_grid(teacher,x,p,y,cut,features,cfg,out/'full_fits',run,
                   configs=[by_id[c] for c in needed],seed=cfg['full_fit_seed'])
    models={}
    for name,cid in names.items():
        model=copy.deepcopy(final[cid]);model['threshold']=selection['thresholds'][cid]
        model['frozen_alias']=name;model['scope_train_row_id_hash']=row_hash(ids.row_id)
        save_model(model,out/'models'/name,features,x.to_numpy()[:200])
        models[name]=model
    models['RULEFIT_REBUILT']=ref['model']
    save_model(ref['model'],out/'models/RULEFIT_REBUILT',features,x.to_numpy()[:200])
    selection['frozen_methods']=sorted(models)
    selection['reference_selection']=ref['selection']
    selection['zero_final_models']=[n for n,m in models.items() if not m['rules']]
    write(out/'SELECTION.json',selection)
    for name in cfg['selectors']:
        write_rule_cards(models[name],ids,x,dataset,out/'rule_cards'/name,cfg)
    write(out/'FROZEN.json',dict(models=inventory(out/'models'),selection_sha256=sha(out/'SELECTION.json'),
        train_row_id_hash=row_hash(ids.row_id),outcomes_read=False,evaluation_used=False))
    finish(out,scope_rows=len(ids),mode=cfg['mode'])
    return selection,models

def fold_development(dataset,fold,cfg,run):
    from .evidence import local_stability
    fid=fold['id'];out=run/fid
    if completed(out):
        log(run,fid+' verified Development resume');return
    folder,ids,x,p,y,full_plans,teacher,cut,prep=load_development(dataset,fold,cfg,cfg['mode'])
    assert_role_ids(dataset,folder,ids)
    out.mkdir(parents=True,exist_ok=True)
    ids[['row_id','group_id','time']].to_csv(out/'development_ids.csv',index=False)
    outer=new_plans(x,y,ids.group_id.to_numpy(),[cfg['assessment']['outer_seed']],cfg['assessment']['outer_folds'])
    write(out/'ASSESSMENT_PLANS.json',outer)
    if cfg['mode']=='smoke':outer=outer[:cfg['smoke']['outer_folds_run']]
    nested_rows=[];overall={};visited=np.zeros(len(ids),int)
    for assessment in outer:
        tr=np.asarray(assessment['train_indices'],int);va=np.asarray(assessment['validation_indices'],int)
        label=f"assessment_seed{assessment['seed']}_split{assessment['split']}"
        dest=out/'nested'/label
        if not completed(dest):
            ai,ax,ap,ay=subset(ids,x,p,y,tr)
            inner=new_plans(ax,ay,ai.group_id.to_numpy(),cfg['seeds'],cfg['group_folds'])
            write(dest/'ASSESSMENT_AUDIT.json',dict(train_indices=tr,assessment_indices=va,
                train_row_id_hash=row_hash(ai.row_id),assessment_row_id_hash=row_hash(ids.row_id.iloc[va]),
                groups_disjoint=not bool(set(ai.group_id)&set(ids.group_id.iloc[va])),
                assessment_rows_not_used_for_training_or_selection=True,reference_historical_oof_used=False))
            sel,models=fit_scope(dataset,ai,ax,ap,ay,teacher,cut,inner,cfg,dest/'fit',run)
            paired=dict(row_index=va,row_id=ids.row_id.iloc[va].to_numpy(dtype=str),
                        group_id=ids.group_id.iloc[va].to_numpy(dtype=str),p_teacher=p[va],y_teacher=y[va])
            rows=[]
            for name,model in models.items():
                a,m=predict(model,x.iloc[va].to_numpy())
                for k,v in a.items():paired[name+'__'+k]=v
                rows.append(dict(dataset=dataset['dataset_id'],fold=fid,assessment=label,method=name,
                    selection_status=sel['status'] if name in cfg['selectors'] else 'fixed_ablation_or_reference',
                    **metrics(y[va],a,p[va]),**complexity(model)))
            for name,cid in sel['aliases'].items():
                members={}
                for plan in inner:
                    tag=f"seed{plan['seed']}_split{plan['split']}"
                    members[tag]=read(dest/'fit/members'/tag/'candidates'/cid/'model/model.json')
                local_stability(members,x.iloc[va].to_numpy(),p[va],y[va],dataset['features'],
                                dest/'evidence'/name,name)
            np.savez_compressed(dest/'predictions.npz',**paired)
            pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
            finish(dest,assessment_rows=len(va),mode=cfg['mode'])
        nested_rows.extend(pd.read_csv(dest/'metrics.csv').to_dict('records'))
        with np.load(dest/'predictions.npz',allow_pickle=False) as z:
            check(np.array_equal(z['row_index'],va),'Assessment cache row mismatch')
            for name in sorted({r['method'] for r in nested_rows}):
                if name not in overall:overall[name]={k:np.full(len(ids),np.nan) for k in FIELDS}
                for k in FIELDS:overall[name][k][va]=z[name+'__'+k]
        visited[va]+=1
    check(np.max(visited)<=1,'Assessment overlap')
    if cfg['mode']=='full':check(np.all(visited==1),'Nested assessment must cover each record exactly once')
    assessed=visited==1;rows=[]
    paired=dict(row_id=ids.row_id.to_numpy(dtype=str)[assessed],group_id=ids.group_id.to_numpy(dtype=str)[assessed],
                p_teacher=p[assessed],y_teacher=y[assessed])
    for name,a in overall.items():
        aa={k:v[assessed] for k,v in a.items()}
        check(all(np.isfinite(v).all() for v in aa.values()),'Missing nested predictions')
        for k,v in aa.items():paired[name+'__'+k]=v
        local=[r for r in nested_rows if r['method']==name]
        rows.append(dict(dataset=dataset['dataset_id'],fold=fid,method=name,assessment_rows=int(assessed.sum()),
             outer_seed=cfg['assessment']['outer_seed'],assessment_folds=len(outer),
             **metrics(y[assessed],aa,p[assessed]),
             rule_count=float(np.mean([r['rule_count'] for r in local])),
             total_conditions=float(np.mean([r['total_conditions'] for r in local])),
             worst_assessment_fidelity_auc=min(r['fidelity_auc'] for r in local),
             worst_assessment_positive_fidelity_f1=min(r['fraud_fidelity_f1'] for r in local)))
    pd.DataFrame(rows).to_csv(out/'nested/metrics.csv',index=False)
    pd.DataFrame(nested_rows).to_csv(out/'nested/assessment_fold_metrics.csv',index=False)
    np.savez_compressed(out/'nested/paired_predictions.npz',**paired)
    # Final full-Development learning does not use nested assessment results.
    fit_scope(dataset,ids,x,p,y,teacher,cut,full_plans,cfg,out/'development',run)
    write(out/'WINDOW_FROZEN.json',dict(development_complete=True,nested_assessment_complete=True,
        evaluation_used=False,outcomes_read=False,mode=cfg['mode'],teacher_frozen=True,
        nested_outer_seed=cfg['assessment']['outer_seed'],nested_outer_partitions=1))
    finish(out,mode=cfg['mode'])

