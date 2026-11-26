"""Audit the shipped benchmark artifacts and leakage-control protocol."""
import unittest,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]/'results'
class TestProtocol(unittest.TestCase):
    def test_outer_disjoint(self):
        splits=json.loads((ROOT/'splits.json').read_text())
        for s in splits:
            self.assertFalse(set(s['train_ids']) & set(s['test_ids']))
    def test_outer_coverage(self):
        splits=json.loads((ROOT/'splits.json').read_text()); groups={}
        for s in splits:groups.setdefault((s['dataset'],s['repeat']),[]).extend(s['test_ids'])
        for ids in groups.values():self.assertEqual(sorted(ids),list(range(len(ids))))
    def test_probabilities(self):
        df=pd.read_csv(ROOT/'predictions.csv');p=[json.loads(x) for x in df.probabilities];self.assertTrue(all(np.all(np.asarray(x)>=0) and abs(sum(x)-1)<1e-8 for x in p))
    def test_reference_equivalence(self):
        df=pd.read_csv(ROOT/'numerical_checks.csv');self.assertLess(df.probability_max_error.max(),1e-7);self.assertLess(df.relative_eigen_residual.max(),1e-9)
    def test_singular_cases(self):
        df=pd.read_csv(ROOT/'nuisance_trials.csv'); bad=df[(df.alpha==0)&(df['rank']<df.dimension)];self.assertGreater(len(bad),0);self.assertTrue(bad.balanced_accuracy.isna().all());self.assertTrue(df[df.alpha>0].balanced_accuracy.notna().all())
    def test_paired_alignment(self):
        df=pd.read_csv(ROOT/'outer_folds.csv');self.assertTrue((df.groupby(['dataset','repeat','fold']).model.nunique()==9).all())
if __name__=='__main__':unittest.main()
