import unittest
import numpy as np
from sklearn.metrics import f1_score
from scripts.threshold_analysis import fit_policies,f1_metrics,best_threshold


class ThresholdAnalysisTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(14)
        self.y=rng.random((127,4))<np.array([.8,.5,.1,.03])
        self.p=rng.random((127,4)).astype(np.float32)
        self.grid=np.array([.1,.3,.5,.7,.9],dtype=np.float32)
        self.groups={'head':(0,1),'tail':(2,3)}

    def test_global_and_group_match_independent_sklearn_search(self):
        policies,_=fit_policies(self.y,self.p,self.grid,self.groups)
        for average in ('macro','micro'):
            objectives=np.array([f1_score(self.y,self.p>=t,average=average,zero_division=0)
                                 for t in self.grid])
            self.assertAlmostEqual(f1_score(self.y,self.p>=policies['global_'+average],
                                           average=average,zero_division=0), objectives.max())
            for group,ids in self.groups.items():
                scores=[f1_score(self.y[:,ids],self.p[:,ids]>=t,average=average,zero_division=0)
                        for t in self.grid]
                actual=f1_score(self.y[:,ids],self.p[:,ids]>=policies['group_'+average][list(ids)],
                                average=average,zero_division=0)
                self.assertAlmostEqual(actual,max(scores))

    def test_six_policies_report_independently_verified_f1(self):
        y=np.array([[1,0]]*90+[[0,1]]*10)
        p=np.array([[.4,.2]]*90+[[.1,.8]]*10,dtype=np.float32)
        results,_=fit_policies(y,p,np.array([.1,.3,.5,.7]),{'head':(0,),'tail':(1,)})
        self.assertEqual(set(results),{'fixed_0p5','global_micro','global_macro','group_micro','group_macro','per_class'})
        for name,t in results.items():
            m=f1_metrics(y,p,t,{'head':(0,),'tail':(1,)})
            for average in ('macro','micro'):
                self.assertAlmostEqual(m['all'][average+'_f1'],f1_score(y,p>=t,average=average,zero_division=0))

    def test_shared_micro_and_macro_can_choose_different_thresholds(self):
        # At .3 the common label gains 90 true positives but the rare label
        # gains 100 false positives; macro and micro weight this differently.
        y=np.array([[1,0]]*90+[[0,0]]*10+[[0,1]])
        p=np.array([[.4,.4]]*100+[[.1,.8]],dtype=np.float32)
        policies,_=fit_policies(y,p,np.array([.3,.5],dtype=np.float32),
                               {'head':(0,),'tail':(1,)})
        self.assertAlmostEqual(float(policies['global_micro'][0]),.3)
        self.assertAlmostEqual(float(policies['global_macro'][0]),.5)

    def test_no_label_variation_falls_back_to_point_five(self):
        y=np.column_stack([np.zeros(10),np.ones(10)])
        p=np.full((10,2),.4)
        policies,_=fit_policies(y,p,self.grid,{'all_classes':(0,1)})
        np.testing.assert_array_equal(policies['per_class'],[.5,.5])

    def test_tie_prefers_point_five_then_ascending_grid(self):
        self.assertEqual(best_threshold([1,1,1],np.array([.25,.5,.75],dtype=np.float32)),.5)
        self.assertEqual(best_threshold([1,1],np.array([.25,.75],dtype=np.float32)),.25)

    def test_evaluation_does_not_refit_thresholds_on_test(self):
        policies,_=fit_policies(self.y,self.p,self.grid,self.groups)
        original={k:v.copy() for k,v in policies.items()}
        for threshold in policies.values():f1_metrics(~self.y,1-self.p,threshold,self.groups)
        for name in policies:np.testing.assert_array_equal(policies[name],original[name])

    def test_overlapping_groups_are_rejected(self):
        with self.assertRaises(ValueError):fit_policies(self.y,self.p,self.grid,{'a':(0,1),'b':(1,2,3)})


if __name__=='__main__':unittest.main()
