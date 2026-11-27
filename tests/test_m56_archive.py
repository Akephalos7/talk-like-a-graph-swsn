"""Offline acceptance checks for the submitted, archived final results."""
import unittest
from pathlib import Path
import pandas as pd
from m34 import FORMATS

ROOT=Path(__file__).resolve().parents[1]

class TestArchivedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r=ROOT/'results/m56'
        cls.q=pd.read_csv(r/'question_bank.csv')
        cls.p=pd.read_csv(r/'llm_predictions.csv')
        cls.c=pd.read_csv(r/'snap_encoding_costs.csv')
        cls.s=pd.read_csv(r/'synthetic_costs.csv')
        cls.m4=pd.read_csv(ROOT/'results/m34/llm_predictions.csv')

    def test_complete_paired_conditions(self):
        keys=['question_id','encoding','style']
        self.assertEqual(len(self.p),256)
        self.assertEqual(self.p.question_id.nunique(),32)
        self.assertEqual(set(self.p.encoding),set(FORMATS))
        self.assertEqual(set(self.p['style']),{'neutral','verify'})
        self.assertFalse(self.p.duplicated(keys).any())
        self.assertTrue((self.p.groupby(['encoding','style','truth']).size()==16).all())
        j=self.p.merge(self.q,on=keys,validate='one_to_one',suffixes=('_p','_q'))
        self.assertEqual(len(j),256)
        for f in ['truth','u','v','graph_id','family','n']:
            self.assertTrue((j[f+'_p']==j[f+'_q']).all(),f)

    def test_accuracy_and_adaptive_token_saving(self):
        p=self.p;self.assertTrue((p.prediction.eq(p.truth)==p.correct).all())
        self.assertTrue(p.prediction.isin(['yes','no']).all())
        d=p[p['style']=='neutral']
        a=d[d.encoding=='adjacency'].sort_values('question_id')
        b=d[((d.family.str.startswith('Facebook'))&(d.encoding=='compact'))|((d.family.str.startswith('Email'))&(d.encoding=='adjacency'))].sort_values('question_id')
        self.assertEqual(int(a.correct.sum()),18)
        self.assertEqual(int(b.correct.sum()),18)
        self.assertEqual(a.question_id.tolist(),b.question_id.tolist())
        self.assertEqual(a.correct.tolist(),b.correct.tolist())
        self.assertAlmostEqual(100*(1-b.prompt_tokens.mean()/a.prompt_tokens.mean()),21.4978736070,places=1)

    def test_roundtrip_evidence_and_first_iteration(self):
        self.assertEqual(len(self.c),32)
        self.assertEqual(len(self.s),240)
        self.assertTrue(self.c.roundtrip.all())
        self.assertTrue(self.s.roundtrip.all())
        self.assertEqual(len(self.m4),96)
        self.assertEqual(int(self.m4[self.m4.encoding=='compact'].correct.sum()),14)

if __name__=='__main__':
    unittest.main()
