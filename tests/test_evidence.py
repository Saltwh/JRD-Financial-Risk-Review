import tempfile,unittest
from pathlib import Path
import numpy as np,pandas as pd
from study.evidence import local_stability,write_rule_cards,overlap
from study.common import read
class Tests(unittest.TestCase):
    def model(self,coef=1.):
        return dict(rules=[dict(input_dtype='float64',conditions=[[0,.5,None,'right']])],
          coefficients=[coef],intercept=.1,center=0.,scale=1.,threshold=.5)
    def test_same_and_opposite_contributions(self):
        c=np.array([[1.],[0.]])
        self.assertEqual(overlap(c,['a'],c,['a'])[0],1.)
        self.assertEqual(overlap(c,['a'],-c,['a'])[0],0.)
        self.assertTrue(np.isnan(overlap(c,['a'],c,['a'])[1]))
    def test_empty_rules_do_not_fake_perfect_contribution_stability(self):
        m=self.model();m['rules']=[];m['coefficients']=[]
        with tempfile.TemporaryDirectory() as d:
            s=local_stability({'a':m,'b':m},np.array([[0.],[1.]]),np.array([.1,.9]),np.array([0,1]),['f'],Path(d),'test')
            self.assertIsNone(s['exact_overlap']['mean'])
            self.assertEqual(s['teacher_positive_all_member_reproduction'],0.)
    def test_card_residual_keeps_full_prediction(self):
        m=self.model();x=pd.DataFrame({'f':[0.,1.]});ids=pd.DataFrame({'row_id':['a','b']})
        with tempfile.TemporaryDirectory() as d:
            write_rule_cards(m,ids,x,dict(features=['f'],feature_dictionary=[]),Path(d),
                   dict(example_records=2,top_k=[0,1,3]))
            values=read(Path(d)/'DEVELOPMENT_TOPK_EXAMPLES.json')
            for row in values:self.assertAlmostEqual(row['intercept_raw']+row['displayed_contribution']+row['residual_contribution'],row['full_raw'])
            self.assertFalse(read(Path(d)/'RULE_REVIEW_CARDS.json')['professional_validation_complete'])
if __name__=='__main__':unittest.main()

