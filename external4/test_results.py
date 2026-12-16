"""Independent post-unblinding checks. No fitting, re-scoring or changes to the lock."""
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,fbeta_score,precision_score,recall_score
from .frozen import OUT
from .report import unblind


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=unblind()

    def test_cohort(self):
        d=self.d
        self.assertEqual(d.token.nunique(),2132)
        self.assertTrue((d.groupby("token").size()==6).all())
        self.assertTrue((d.groupby(["run","fold"]).activity.nunique()==79).all())
        e=pd.read_csv(OUT/"enrollment.csv")
        self.assertEqual(e.token.nunique(),89)
        self.assertFalse(set(d.token)&set(e.token))
        self.assertFalse(e[e.suspected].accepted.any())
        profiles=pd.read_csv(OUT/"profiles.csv")
        self.assertEqual(len(profiles),26)
        self.assertTrue((profiles.groupby("fold").accepted.sum()==e.groupby("fold").accepted.sum()).all())

    def test_weighted(self):
        df=pd.read_csv(OUT/"metrics.csv")
        for (k,run),g in self.d.groupby(["fold","run"]):
            for unit in ("component","recording"):
                w=None
                if unit=="component":
                    w=1/g.component_1.map(g.component_1.value_counts())
                    self.assertAlmostEqual(w.sum(),1200)
                tn,fp,fn,tp=confusion_matrix(g.fall,g.alarm,sample_weight=w).ravel()
                params=dict(y_true=g.fall,y_pred=g.alarm,sample_weight=w)
                expected=[tn,fp,fn,tp,recall_score(**params),recall_score(**params,pos_label=0),
                          precision_score(**params),fbeta_score(**params,beta=1),
                          fbeta_score(**params,beta=2),fp/(fp+tn)]
                row=df[(df.unit==unit)&(df.fold==str(k))&(df.run==run)].iloc[0]
                np.testing.assert_allclose(row.iloc[3:].to_numpy(float),expected)

    def test_intervals(self):
        ci=pd.read_csv(OUT/"intervals.csv")
        self.assertTrue((ci.draws==5000).all())
        for _,g in ci.groupby(["metric","unit"]):
            t=g.pivot(index="contrast",columns="fold",values="estimate")
            np.testing.assert_allclose(t["mean"],(t["1"]+t["4"])/2,atol=1e-12)
            np.testing.assert_allclose(t.loc["Personal-V2"],t.loc["Personal"]-t.loc["V2"],atol=1e-12)

    def test_group_membership(self):
        w=pd.read_csv(OUT/"custodian.csv")
        self.assertEqual(w.groupby("component_1").role.apply(lambda role:(role=="test").nunique()).max(),1)
        self.assertEqual(w.loc[w.role=="test","component_1"].nunique(),1200)
        self.assertFalse(w.loc[w.candidate,"role"].eq("test").any())

