import unittest
import pandas as pd
import numpy as np
import train as t

s = pd.read_csv("scores.csv", index_col=0)
out = pd.read_csv("submission.csv")
template = t.read("sample_submission")
x = t.read("train")


class Checks(unittest.TestCase):
    def test_results(self):
        self.assertTrue(s.index.is_unique and not s.empty)

    def test_empty_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([], dtype=int))

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([1, 1]))

    def test_missing_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([np.nan]))

    def test_infinite_values(self):
        with self.assertRaises(ValueError):
            t.finite(np.array([np.inf]))

    def test_template_columns(self):
        self.assertTrue(list(out)==list(template))

    def test_prediction_order(self):
        self.assertTrue(out.iloc[:,0].equals(template.iloc[:,0]))

    def test_complete_predictions(self):
        self.assertTrue(not out.isna().any().any())

    def test_finite_scores(self):
        self.assertTrue(np.isfinite(s.values).all())

    def test_separate_ids(self):
        self.assertTrue(not x.iloc[:,0].isin(out.iloc[:,0]).any())

    def test_four_benchmarks(self):
        self.assertTrue(len(s)==4)

    def test_two_rules(self):
        self.assertTrue(x.rule.nunique()==2)

    def test_probabilities(self):
        self.assertTrue(out[t.LABEL].between(0,1).all())

    def test_macro_average(self):
        self.assertTrue(np.allclose(s.iloc[:,:2].mean(axis=1), s.mean_auc))

    def test_training_labels(self):
        self.assertTrue(set(x[t.LABEL])=={0,1})

    def test_no_query_in_support(self):
        import refine as r
        q = x.iloc[:100]
        pool = r.support(x.iloc[100:], q)
        self.assertFalse(pool.key.isin(r.normalize(q.body)).any())
