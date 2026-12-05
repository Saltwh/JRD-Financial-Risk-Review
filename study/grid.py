import copy, numpy as np
from scipy.special import expit
from route.candidates import configs as old_configs
from route.budget_models import make
from route.budget_algorithms import prepare_stats
from route.models import threshold,logit
from route.rules import key
from .common import *

def all_configs(cfg):
    primary=old_configs(cfg)
    check(len(primary)==32,'Primary grid must contain original 32 configurations')
    allrows=copy.deepcopy(primary);seen={c['id'] for c in allrows};ablations=[]
    for source in cfg['ablation_sources']:
        for method in cfg['ablation_support_methods']:
            for budget in cfg['budgets']:
                c=dict(id=f'{source}_{method}_uniform_{budget}_a10',pool=source,method=method,
                       balance='uniform',budget=budget,alpha=10.)
                ablations.append(c['id'])
                if c['id'] not in seen:allrows.append(c);seen.add(c['id'])
    for budget in cfg['budgets']:
        base=f'TREE_L2_JOINT_COST_uniform_{budget}_a10'
        for weighting in cfg['ablation_weighting']:
            c=dict(id=f'TREE_L2_SUPPORT_COST_{weighting}_{budget}',pool='TREE_L2',
                   method='WEIGHT_'+weighting,balance='uniform',budget=budget,alpha=10.,
                   support_base=base)
            allrows.append(c);ablations.append(c['id'])
    check(len(allrows)==46 and len(set(c['id'] for c in allrows))==46,'Ablation grid identity mismatch')
    return primary,allrows,ablations

def on_fixed_support(z,t,y,rules,c,stats,base_trace,cfg):
    selected=[int(v['candidate_index']) for v in base_trace]
    check(len(selected)==len(set(selected)),'Duplicate selected support')
    beta=np.zeros(z.shape[1])
    if selected:
        if c['method']=='WEIGHT_INDEPENDENT':
            beta[selected]=stats['xty'][selected]/(np.diag(stats['gram'])[selected]+cfg['ridge_alpha'])
        else:
            design=stats['q'][:,selected]*np.sqrt(stats['weights'])[:,None]
            target=(t-stats['target_mean'])*np.sqrt(stats['weights'])
            result,_,rank,_=np.linalg.lstsq(design,target,rcond=cfg['ols_rcond'])
            beta[selected]=result
    rawcoef=beta/stats['sd'];intercept=stats['target_mean']-float(stats['mu']@rawcoef)
    active=np.abs(rawcoef)>cfg['zero_tolerance']
    raw=z[:,active]@rawcoef[active]+intercept
    center=float(raw.mean());scale=float(raw.std()) or 1.
    if scale<1e-12:scale=1.
    model=dict(rules=[r for j,r in enumerate(rules) if active[j]],coefficients=rawcoef[active].tolist(),
       intercept=intercept,center=center,scale=scale,threshold=threshold(y,(raw-center)/scale),
       candidate=c,target='teacher clipped probability logit',score_is_probability=False,
       fixed_selected_support=[key(rules[j]) for j in selected],
       fit_metadata=dict(selected_support_count=len(selected),target_balance='uniform',
          training_mean_selected_hits=float(z[:,selected].sum(1).mean()) if selected else 0.,
          training_max_selected_hits=int(z[:,selected].sum(1).max()) if selected else 0,
          conditional_on_ridge_cost_support=True,ols_rcond=cfg['ols_rcond'] if c['method']=='WEIGHT_OLS' else None))
    return model,[dict(candidate_index=j,same_support_as=c['support_base']) for j in selected]

def fit_grid(teacher,x,p,y,cut,features,cfg,out,run,configs=None,seed=17):
    from .sources import prepare_source
    if configs is None:configs=all_configs(cfg)[1]
    guard_training_scope(out,teacher,x,p,y,cut,{**cfg,'source_seed':seed},configurations=configs)
    models={};tracecache={}
    for source in sorted(set(c['pool'] for c in configs)):
        relevant=[c for c in configs if c['pool']==source]
        if all(completed(out/'candidates'/c['id']) for c in relevant):
            for c in relevant:
                models[c['id']]=read(out/'candidates'/c['id']/'model/model.json')
            continue
        rules,z,meta=prepare_source(teacher,x,p,cut,features,source,cfg,seed=seed,out=out/'pools'/source)
        for balance in sorted(set(c['balance'] for c in relevant)):
            selected_cfg=[c for c in relevant if c['balance']==balance]
            stats=prepare_stats(z,logit(p),y,balance);stats['target_centered']=logit(p)-stats['target_mean'];cache={}
            # Base selections occur before their conditional weighting interventions.
            selected_cfg.sort(key=lambda c:c['method'].startswith('WEIGHT_'))
            for c in selected_cfg:
                dest=out/'candidates'/c['id']
                if completed(dest):
                    model=read(dest/'model/model.json')
                    trace=read(dest/'TRACE.json')
                else:
                    log(run,'fit '+out.name+' '+c['id'])
                    if c['method'].startswith('WEIGHT_'):
                        base=c['support_base']
                        if base not in tracecache:
                            tracecache[base]=read(out/'candidates'/base/'TRACE.json')
                        model,trace=on_fixed_support(z,logit(p),y,rules,c,stats,tracecache[base],cfg)
                    else:
                        model,trace=make(z,logit(p),y,rules,c,stats,cfg,cache)
                        if c['method']=='JOINT_COST':
                            model['fixed_selected_support']=[key(rules[v['candidate_index']]) for v in trace]
                    save_model(model,dest/'model',features,x.to_numpy()[:200])
                    write(dest/'TRACE.json',trace)
                    if c['method']=='JOINT_COST' and c['pool']=='TREE_L2' and c['balance']=='uniform':
                        indices=[int(v['candidate_index']) for v in trace]
                        q=stats['q'][:,indices]*np.sqrt(stats['weights'])[:,None]
                        singular=np.linalg.svd(q,compute_uv=False)
                        tolerance=(singular[0]*cfg['ols_rcond']) if len(singular) else 0.
                        rank=int(np.sum(singular>tolerance))
                        gram=stats['gram'][np.ix_(indices,indices)]
                        counts=z[:,indices].sum(0);hits=z[:,indices].T@z[:,indices]
                        union=counts[:,None]+counts[None,:]-hits
                        jaccard=np.divide(hits,union,out=np.zeros_like(hits),where=union>0)
                        upper=np.triu_indices(len(indices),1)
                        write(dest/'SELECTED_MATRIX_DIAGNOSTICS.json',dict(selected_support_count=len(indices),rank=rank,
                            rank_deficient=rank<len(indices),ols_rcond=cfg['ols_rcond'],
                            condition_number=float(singular[0]/singular[-1]) if len(singular) and singular[-1]>tolerance else None,
                            mean_pairwise_activation_jaccard=float(jaccard[upper].mean()) if len(upper[0]) else None,
                            training_only=True,diagnostic_does_not_select_rules=True))
                    write(dest/'TRAINING_AUDIT.json',dict(train_row_id_hash=row_hash(x.attrs.get('row_ids',x.index)),
                       candidate=c,source_meta=meta,empty_effective_model=len(model['rules'])==0,
                       selected_support_count=model['fit_metadata']['selected_support_count'],
                       evaluation_used=False))
                    finish(dest)
                tracecache[c['id']]=trace;models[c['id']]=model
    return models

def metrics(y,a,p):
    from route.metrics import fidelity
    from sklearn.metrics import precision_score,recall_score
    v=fidelity(y,a,p,logit(p))
    probability=expit(a['raw_score'])
    v.update(teacher_probability_rmse=float(np.sqrt(np.mean((probability-p)**2))),
      teacher_probability_mae=float(np.mean(abs(probability-p))),
      fraud_fidelity_precision=float(precision_score(y,a['pred'],zero_division=0)),
      fraud_fidelity_recall=float(recall_score(y,a['pred'],zero_division=0)))
    return v

