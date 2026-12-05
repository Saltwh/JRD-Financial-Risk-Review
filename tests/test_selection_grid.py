import copy,unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from study.common import ROOT,read,guard_training_scope
from study.grid import all_configs,on_fixed_support
from study.selection import choose_both
from route.budget_algorithms import prepare_stats
class Tests(unittest.TestCase):
    def setUp(self):self.cfg=read(ROOT/'configs/experiment.json')
    def table(self):
        primary,_,_=all_configs(self.cfg);rows=[];search=[]
        for j,c in enumerate(primary):
            for k,s in enumerate(self.cfg['seeds']):
                f1=([.56,.7,.8][k] if j==0 else .65) if j<=1 else .2
                rows.append(dict(candidate=c['id'],seed=s,fidelity_auc=.95,
                  fraud_fidelity_f1=f1,fidelity_macro_f1=.85,coverage=1.,
                  mean_active_rules=1. if j==0 else 2.,p90_active_rules=3.,
                  maximum_member_rules=10,teacher_probability_rmse=.1))
            search.append(dict(candidate=c['id'],fidelity_auc=.95,fraud_fidelity_f1=.7,
                  fidelity_macro_f1=.85,mean_active_rules=1. if j==0 else 2.,rule_count=10,total_conditions=20))
        ref=pd.DataFrame([dict(seed=s,fidelity_auc=.94,fraud_fidelity_f1=.55,
             fidelity_macro_f1=.8,coverage=1.,mean_active_rules=20.,p90_active_rules=30.) for s in self.cfg['seeds']])
        return primary,pd.DataFrame(search),pd.DataFrame(rows),ref
    def test_primary_is_32_and_ablations_do_not_expand_selector(self):
        primary,allrows,ab=all_configs(self.cfg)
        self.assertEqual((len(primary),len(allrows),len(ab)),(32,46,16))
        self.assertEqual(len(set(c['id'] for c in allrows)),46)
    def test_worst_seed_changes_ranking_without_changing_eligibility(self):
        primary,search,rows,ref=self.table();s=choose_both(search,rows,ref,primary,self.cfg)
        self.assertEqual(s['aliases']['LOW_ACT'],primary[0]['id'])
        self.assertEqual(s['aliases']['WORST_SEED'],primary[1]['id'])
        self.assertEqual(set(s['reference_passed_candidates']),{primary[0]['id'],primary[1]['id']})
    def test_failure_uses_shared_fallback(self):
        primary,search,rows,ref=self.table();rows.fraud_fidelity_f1=.1
        s=choose_both(search,rows,ref,primary,self.cfg)
        self.assertTrue(s['fallback_shared_with_original'])
        self.assertEqual(s['aliases']['LOW_ACT'],s['aliases']['WORST_SEED'])
        self.assertNotIn('TARGET_PASSED',s['status'])
    def test_independent_and_ols_share_selected_support(self):
        z=np.array([[0,0],[0,0],[1,1],[1,1]],float);t=np.array([-1,-1,1,1],float);y=t>0
        stats=prepare_stats(z,t,y,'uniform');stats['target_centered']=t-stats['target_mean']
        rules=[dict(input_dtype='float64',conditions=[[0,None,.5,'right']]),
               dict(input_dtype='float64',conditions=[[1,None,.5,'right']])]
        models=[]
        for method in ['WEIGHT_INDEPENDENT','WEIGHT_OLS']:
            c=dict(method=method,support_base='same',id=method)
            m,_=on_fixed_support(z,t,y,rules,c,stats,[dict(candidate_index=0),dict(candidate_index=1)],self.cfg)
            models.append(m)
        self.assertEqual(models[0]['fixed_selected_support'],models[1]['fixed_selected_support'])
        self.assertTrue(models[1]['fit_metadata']['conditional_on_ridge_cost_support'])
        raw=z@np.array(models[1]['coefficients'])+models[1]['intercept']
        self.assertTrue(np.allclose(raw,t))
if __name__=='__main__':unittest.main()

