import tempfile,unittest,copy
from pathlib import Path
import pandas as pd,numpy as np
from study.common import guard_training_scope,read,ROOT
from study.data import new_plans
class FakeTeacher:
    def get_booster(self):return self
    def save_raw(self,raw_format='ubj'):return b'frozen-test-teacher'
class Tests(unittest.TestCase):
    def test_group_isolation_and_exact_oof(self):
        x=np.arange(120).reshape(-1,1);g=np.repeat(np.arange(30),4);y=np.repeat(np.tile([0,1],15),4)
        plans=new_plans(x,y,g,[17,42,83],3)
        self.assertEqual(len(plans),9)
        for plan in plans:self.assertFalse(set(g[plan['train_indices']])&set(g[plan['validation_indices']]))
    def test_cached_scope_rejects_other_record_ids(self):
        x=pd.DataFrame({'a':[0.,1.]});x.attrs['row_ids']=['a','b']
        cfg=read(ROOT/'configs/experiment.json')
        with tempfile.TemporaryDirectory() as d:
            guard_training_scope(Path(d),FakeTeacher(),x,np.array([.1,.9]),np.array([0,1]),.5,cfg)
            x.attrs['row_ids']=['c','d']
            with self.assertRaisesRegex(ValueError,'identity changed'):
                guard_training_scope(Path(d),FakeTeacher(),x,np.array([.1,.9]),np.array([0,1]),.5,cfg)
if __name__=='__main__':unittest.main()

