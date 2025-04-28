import unittest
import train as t
import numpy as np
import pandas as pd

s = pd.read_csv("scores.csv", index_col=0)
out = pd.read_csv("submission.csv")
template = t.read("sample_submission")
x = t.features(t.read("test"))


class Checks(unittest.TestCase):
    def test_scores(self):
        self.assertFalse(s.isna().any().any())

    def test_episode_count(self):
        self.assertTrue(len(out)==250000)

    def test_error_metric_ordering(self):
        self.assertTrue(s.rmse.ge(s.mae).all())

    def test_model_count(self):
        self.assertTrue(len(s)==5)

    def test_identifier_exclusion(self):
        self.assertTrue("id" not in x)

    def test_label_exclusion(self):
        self.assertTrue(t.TARGET not in x)

    def test_ad_density(self):
        self.assertTrue(x.ad_rate.dropna().ge(0).all())

    def test_episode_parsing(self):
        self.assertTrue(x.episode.notna().any())

    def test_template_schema(self):
        self.assertTrue(list(out)==list(template))

    def test_row_order(self):
        self.assertTrue(out.iloc[:,0].equals(template.iloc[:,0]))

    def test_finite_predictions(self):
        self.assertTrue(np.isfinite(out.iloc[:,1:]).all().all())
