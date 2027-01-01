import unittest, time, itertools
import numpy as np
from quota_gate import allowed,selected
from ensemble import joint,objective,infer
import independent_audit,audit_joint,evidence,local_law
from verify_evidence import moments

class Quota(unittest.TestCase):
    def test_strict(self):
        for used,expected in [(0,True),(49,True),(50,False),(51,False),(101,False),(-1,False),
                              (True,False),(None,False),(float('nan'),False)]:
            self.assertEqual(allowed({'primary':{'usedPercent':used}}),expected)
    def test_missing_stale_and_exhausted(self):
        ok={'primary':{'usedPercent':3}}
        for d in [None,{}, {'primary':{}},{'primary':{'usedPercent':0,'resetsAt':1}},
                  dict(ok,secondary={'usedPercent':50}),dict(ok,spendControlReached=True),
                  dict(ok,rateLimitReachedType='rate_limit_reached'),
                  dict(ok,individualLimit={'remainingPercent':50,'resetsAt':time.time()+800})]:
            self.assertFalse(allowed(d))
        self.assertTrue(allowed(dict(ok,secondary={'usedPercent':49})))
    def test_scope_and_denial(self):
        ok={'primary':{'usedPercent':20}}
        resp={'rateLimits':ok,'rateLimitsByLimitId':{'a':ok,'b':{'primary':{'usedPercent':78}}}}
        self.assertFalse(allowed(selected(resp)))
        self.assertTrue(allowed(selected(resp,'a')))
        self.assertFalse(allowed(selected(resp,'b')))
        for reason in (None,False):
            self.assertFalse(allowed(selected(dict(resp,ordinaryUsageAllowed=reason),'a')))

class Physics(unittest.TestCase):
    def test_binary(self):
        self.assertTrue(independent_audit.audit(infer)['passed'])
    def test_hidden(self):
        self.assertTrue(audit_joint.audit(joint,objective)['passed'])
    def test_correlations(self):
        stats=moments()
        self.assertLess(stats['max_pair_gap'],1e-12)
        self.assertGreater(stats['four_gap'],.14)
    def test_evidence(self):
        self.assertLess(evidence.audit()['maximum_absolute_error'],1e-10)
    def test_domain_walls(self):
        self.assertLess(local_law.audit()['max_error'],1e-10)
    def test_long_and_single(self):
        rng=np.random.default_rng(42)
        for L in (1,2,3,7,32,129):
            x=rng.choice([-1,0,1],(10,L))
            theta=[1.11,1.42,1.56]
            m,_,w=local_law.marginal(theta,x,0)
            _,p,f=evidence.mix(theta,x)
            np.testing.assert_allclose(m,f['soft'],atol=2e-12)
            np.testing.assert_allclose(w,np.broadcast_to(p[:,None],w.shape),atol=2e-12)
            n,r,t=local_law.marginal(theta,-x)
            mm,rr,tt=local_law.marginal(theta,x)
            for a,b in [(-n,mm),(r,rr),(t,tt)]:np.testing.assert_allclose(a,b,atol=1e-12)
    def test_bad_mask(self):
        for x in [np.ones((4,0)),np.array([[.4,1.]])]:
            for f in [evidence.mix,local_law.marginal]:
                with self.assertRaises(ValueError):f([1.,1.,1.],x)
if __name__=='__main__':unittest.main()
