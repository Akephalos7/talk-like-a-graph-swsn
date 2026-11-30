"""Offline validation of the 50/100-node scaling evidence; no model download."""
from pathlib import Path
import gzip,hashlib,json,unittest
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/m56_scaling'
KEYS=['question_id','encoding','style']
class ScalingArchiveTests(unittest.TestCase):
 def setUp(self):
  self.p=pd.read_csv(OUT/'llm_predictions.csv',keep_default_na=False)
  self.q=pd.read_csv(OUT/'question_bank.csv.gz',keep_default_na=False)
 def test_balanced_paired_bank(self):
  p,q=self.p,self.q
  self.assertEqual(len(p),256);self.assertEqual(len(q),256)
  self.assertEqual(q.question_id.nunique(),32);self.assertEqual(q.graph_id.nunique(),8)
  self.assertEqual(set(q.n),{50,100})
  self.assertFalse(p.duplicated(KEYS).any());self.assertFalse(q.duplicated(KEYS).any())
  self.assertTrue((q.groupby(['n','encoding','style','truth']).size()==8).all())
  join=p.merge(q,on=KEYS,suffixes=('_p','_q'),validate='one_to_one')
  self.assertEqual(len(join),256)
  for c in ['graph_id','family','n','u','v','truth']:
   self.assertTrue((join[c+'_p']==join[c+'_q']).all(),c)
  self.assertTrue(p.prediction.isin(['yes','no','invalid']).all())
  self.assertTrue((p.correct==(p.prediction==p.truth)).all())
 def test_exact_encoding_and_configuration(self):
  c=pd.read_csv(OUT/'snap_encoding_costs.csv')
  self.assertEqual(len(c),32);self.assertTrue(c.roundtrip.all())
  r=json.loads((OUT/'run_config.json').read_text())
  self.assertEqual(r['expected_responses'],256)
  self.assertEqual(hashlib.sha256(gzip.decompress((OUT/'question_bank.csv.gz').read_bytes())).hexdigest(), r['question_bank_sha256'])
  self.assertEqual(r['model_weights_sha256'],'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe')
  self.assertEqual(r['model_revision'],'7ae557604adf67be50417f59c2c2f167def9a775')
  self.assertEqual(r['dtype'],'torch.bfloat16')
  self.assertTrue((self.p.prompt_tokens+5<=32768).all())
 def test_size_specific_summary(self):
  p=self.p.copy()
  p['correct']=p.prediction==p.truth;p['invalid']=p.prediction=='invalid';p['yes_response']=p.prediction=='yes'
  a=p[((p.family.str.startswith('Facebook'))&(p.encoding=='compact'))|((p.family.str.startswith('Email'))&(p.encoding=='adjacency'))].copy()
  self.assertEqual(len(a),64)
  a['encoding']='adaptive'
  s=pd.concat([p,a]).groupby(['style','encoding','n']).agg(questions=('correct','size'),correct=('correct','sum'),accuracy=('correct','mean'),mean_prompt_tokens=('prompt_tokens','mean'),yes_rate=('yes_response','mean'),invalid=('invalid','sum')).reset_index()
  archive=pd.read_csv(OUT/'comparison_by_size.csv')
  pd.testing.assert_frame_equal(s,archive)
if __name__=='__main__':unittest.main()
