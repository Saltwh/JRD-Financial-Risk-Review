"""Synthetic-only checks; no formal financial experiment is executed."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from route.budget_algorithms import prepare_stats,budget_greedy,deduplicate

class BudgetGreedyTests(unittest.TestCase):
    def toy(self,n=120,p=12):
        rng=np.random.default_rng(123)
        z=(rng.random((n,p))<np.linspace(.08,.8,p)).astype(float)
        y=2*z[:,0]-z[:,3]+.3*z[:,min(7,p-1)]+rng.normal(0,.02,n)
        return z,y,(y>np.median(y)).astype(int)
    def direct(self,stats,selected,alpha):
        if not selected: return stats["target_ss"],stats["target_ss"]
        idx=np.asarray(selected); a=stats["gram"][np.ix_(idx,idx)]+alpha*np.eye(len(idx))
        beta=np.linalg.solve(a,stats["xty"][idx]); obj=stats["target_ss"]-stats["xty"][idx]@beta
        return obj,obj-alpha*(beta@beta)
    def test_joint_gain_matches_direct_ridge_each_prefix(self):
        z,y,t=self.toy()
        for balance in ("uniform","balanced"):
            st=prepare_stats(z,y,t,balance); selected,trace=budget_greedy(st,z,10,12,12,10)
            before=st["target_ss"]
            for k,row in enumerate(trace,1):
                obj,sse=self.direct(st,selected[:k],10)
                self.assertAlmostEqual(before-obj,row["joint_ridge_objective_gain"],9)
                self.assertAlmostEqual(obj,row["regularized_objective_after"],9)
                self.assertAlmostEqual(sse,row["weighted_sse_after"],9); before=obj
    def test_objective_gain_and_sse_gain_differ(self):
        z,y,t=self.toy(); _,trace=budget_greedy(prepare_stats(z,y,t),z,10,6,12,10)
        self.assertTrue(any(abs(r["joint_ridge_objective_gain"]-r["weighted_sse_gain"])>1e-4 for r in trace))
    def test_all_budgets_hold_at_every_prefix(self):
        z,y,t=self.toy(200,30); st=prepare_stats(z,y,t)
        for mode in ("gain","cost"):
            selected,trace=budget_greedy(st,z,.75,5,2,10,mode)
            self.assertLessEqual(len(selected),5)
            for k,r in enumerate(trace,1):
                hits=z[:,selected[:k]].sum(1)
                self.assertLessEqual(hits.mean(),.75+1e-10); self.assertLessEqual(hits.max(),2)
                self.assertAlmostEqual(hits.mean(),r["discovery_mean_active"],12)
                self.assertEqual(int(hits.max()),r["discovery_max_active"])
    def test_joint_gain_prefers_complement_to_marginally_stronger_duplicate(self):
        pairs=np.tile(np.array([[0,0],[0,1],[1,0],[1,1]]),(100,1))
        z=np.column_stack((pairs[:,0],pairs[:,1],pairs[:,0])); y=2*z[:,0]+z[:,1]
        st=prepare_stats(z,y,(y>1).astype(int))
        self.assertGreater(abs(st["xty"][2]),abs(st["xty"][1]))
        selected,_=budget_greedy(st,z,2,2,3,10); self.assertEqual(selected,[0,1])
    def test_near_duplicates_stay_finite_and_match_joint_solution(self):
        z,y,t=self.toy(150,6); z[:,1]=z[:,0]; z[:,2]=z[:,0]; z[0,2]=1-z[0,2]
        st=prepare_stats(z,y,t); selected,trace=budget_greedy(st,z,10,6,6,10)
        for k,r in enumerate(trace,1):
            obj,_=self.direct(st,selected[:k],10)
            self.assertAlmostEqual(obj,r["regularized_objective_after"],9)
            self.assertGreater(r["schur_denominator"],0); self.assertTrue(np.isfinite(r["selection_criterion"]))
    def test_balanced_centering_preserves_raw_activation_cost(self):
        z,y,t=self.toy(100,7); t=np.r_[np.zeros(90),np.ones(10)]
        st=prepare_stats(z,y,t,"balanced"); w=st["weights"]
        np.testing.assert_allclose(w@st["q"],0,atol=1e-12)
        np.testing.assert_allclose(np.diag(st["gram"]),100,atol=1e-10)
        np.testing.assert_allclose(st["activation_cost"],z.mean(0))
        self.assertAlmostEqual(w.mean(),1); self.assertAlmostEqual(w[:90].sum(),w[90:].sum())
    def test_cost_and_gain_modes_can_differ(self):
        z=np.tile(np.array([[u,v] for u in (0,1) for v in [0]*9+[1]]),(10,1)).astype(float)
        y=z[:,0]+.85*z[:,1]; st=prepare_stats(z,y,(y>.5).astype(int))
        free,_=budget_greedy(st,z,5,1,2,10,"gain",[1,1])
        cost,_=budget_greedy(st,z,5,1,2,10,"cost",[1,1])
        self.assertEqual(free,[0]); self.assertEqual(cost,[1])
    def test_zero_limits_stop_without_relaxation(self):
        z,y,t=self.toy(); st=prepare_stats(z,y,t)
        self.assertEqual(budget_greedy(st,z,0,10,5,10),([],[]))
        self.assertEqual(budget_greedy(st,z,10,10,0,10),([],[]))
    def test_constant_target_selects_no_noise(self):
        z,_,t=self.toy(); st=prepare_stats(z,np.ones(len(z)),t)
        self.assertEqual(budget_greedy(st,z,10,10,10,10),([],[]))
    def test_invalid_binary_input_class_and_cache(self):
        z,y,t=self.toy(); invalid=z.copy(); invalid[0,0]=.5
        with self.assertRaises(ValueError): prepare_stats(invalid,y,t)
        with self.assertRaises(ValueError): prepare_stats(z,y,np.zeros(len(z)),"balanced")
        st=prepare_stats(z,y,t); st["activation_cost"]=np.zeros(z.shape[1])
        with self.assertRaises(ValueError): budget_greedy(st,z,10,10,10,10)




class DiscoveryDeduplicationTests(unittest.TestCase):
    @staticmethod
    def match(x,rules):
        columns=[]
        for r in rules:
            a=x.astype(np.float32) if r["input_dtype"]=="float32" else x
            hits=np.ones(len(a),bool)
            for f,lo,hi,closed in r["conditions"]:
                if lo is not None: hits&=(a[:,f]>=lo) if closed=="left" else (a[:,f]>lo)
                if hi is not None: hits&=(a[:,f]<hi) if closed=="left" else (a[:,f]<=hi)
            columns.append(hits)
        return np.column_stack(columns).astype(float)
    def test_discovery_duplicate_is_not_validation_logical_equivalence(self):
        discovery=np.array([[0,0],[1,0],[2,0],[3,0]],float)
        rules=[
            {"input_dtype":"float64","conditions":[[0,.8,None,"left"]]},
            {"input_dtype":"float64","conditions":[[0,.5,None,"left"],[1,-10,None,"left"]]},
            {"input_dtype":"float64","conditions":[[0,.5,None,"left"]]},
            {"input_dtype":"float64","conditions":[]},
            {"input_dtype":"float64","conditions":[[0,None,-1,"left"]]},
        ]
        z=self.match(discovery,rules); keep,mapping=deduplicate(z,rules)
        self.assertEqual(keep,[2])
        self.assertEqual([r["representative_index"] for r in mapping],[2,2,2,None,None])
        self.assertEqual(mapping[3]["reason"],"constant_one")
        self.assertEqual(mapping[4]["reason"],"constant_zero")
        np.testing.assert_array_equal(z[:,0],z[:,2])
        validation=np.array([[.7,0]],float)
        val=self.match(validation,rules)
        self.assertNotEqual(val[0,0],val[0,2])
        # The function accepts no Validation argument: its decision stays fixed.
        self.assertEqual(deduplicate(z,rules)[0],keep)
    def test_same_boundary_count_prefers_fewer_variables(self):
        x=np.array([[0,0],[1,0],[2,0],[3,0]],float)
        rules=[
            {"input_dtype":"float64","conditions":[[0,.5,None,"left"],[1,-10,None,"left"]]},
            {"input_dtype":"float64","conditions":[[0,.5,3.5,"left"]]},
        ]
        keep,mapping=deduplicate(self.match(x,rules),rules)
        self.assertEqual(keep,[1])
        self.assertEqual(mapping[0]["finite_boundaries"],mapping[1]["finite_boundaries"])
        self.assertEqual(mapping[1]["variables"],1)
    def test_central_gain_and_boundary_parameters_are_effective(self):
        z=np.tile(np.array([[u,v] for u in (0,1) for v in [0]*9+[1]]),(10,1)).astype(float)
        y=z[:,0]+.85*z[:,1]; st=prepare_stats(z,y,(y>.5).astype(int))
        self.assertEqual(budget_greedy(st,z,5,2,2,10,min_relative_gain=1)[0],[])
        no_boundary,_=budget_greedy(st,z,5,1,2,10,"cost",[1,10],boundary_cost=0)
        with_boundary,_=budget_greedy(st,z,5,1,2,10,"cost",[1,10],boundary_cost=.02)
        self.assertEqual(no_boundary,[1]); self.assertEqual(with_boundary,[0])
        with self.assertRaises(ValueError): budget_greedy(st,z,5,1,2,10,min_relative_gain=-1)
        with self.assertRaises(ValueError): budget_greedy(st,z,5,1,2,10,boundary_cost=-1)

if __name__=="__main__": unittest.main()

