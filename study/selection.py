import numpy as np, pandas as pd
from route.selection import choose as original_choose
from .common import check

def choose_both(search,seedrows,reference,primary,cfg):
    legacy=original_choose(search,seedrows,reference,primary,cfg)
    eligible=legacy['reference_passed_candidates'];low=legacy['aliases']['BUDGET_SELECTED']
    records=[];ref=reference.set_index('seed')
    for cid in eligible:
        block=seedrows[seedrows.candidate==cid].set_index('seed')
        r=search[search.candidate==cid].iloc[0]
        records.append(dict(candidate=cid,
           worst_f1_margin=min(float(block.loc[s,'fraud_fidelity_f1']-ref.loc[s,'fraud_fidelity_f1']+cfg['margins']['fraud_fidelity_f1']) for s in cfg['seeds']),
           worst_macro_margin=min(float(block.loc[s,'fidelity_macro_f1']-ref.loc[s,'fidelity_macro_f1']+cfg['margins']['fidelity_macro_f1']) for s in cfg['seeds']),
           worst_probability_rmse=max(float(block.loc[s,'teacher_probability_rmse']) for s in cfg['seeds']),
           mean_auc=float(r.fidelity_auc),mean_active_rules=float(r.mean_active_rules)))
    if records:
        table=pd.DataFrame(records)
        for field,maximize in [('worst_f1_margin',True),('worst_macro_margin',True),('worst_probability_rmse',False),('mean_auc',True),('mean_active_rules',False)]:
            best=table[field].max() if maximize else table[field].min()
            table=table[np.abs(table[field]-best)<=cfg['tie_tolerance']]
        robust=str(table.sort_values('candidate').iloc[0].candidate)
    else:robust=low
    return dict(aliases={'LOW_ACT':low,'WORST_SEED':robust},status=legacy['status'],
        candidate_checks=legacy['candidate_checks'],reference_passed_candidates=eligible,
        oof_budget_eligible=legacy['oof_budget_eligible'],robust_ranking_records=records,
        fallback_shared_with_original=not bool(records),evaluation_used=False,
        reference_identity='current scope rebuilt RuleFit',new_ablation_candidates_used_for_main_selection=False)

