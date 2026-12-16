import unittest
import analysis as a


class TestMortality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.scores = a.clusters(a.load())
        cls.metrics = a.evaluate(cls.df)

    def test_snapshot(self):
        self.assertEqual(len(self.df), 185)
        self.assertEqual(len(self.df[a.FEATURES].drop_duplicates()), 111)

    def test_groups(self):
        self.assertEqual(self.df.Cluster.value_counts().to_dict(), {1:162, 2:23})
        self.assertAlmostEqual(self.scores[2], 0.6581061, places=6)

    def test_holdout(self):
        rows = self.metrics[self.metrics.split == 'holdout']
        self.assertEqual(rows.correct.tolist(), [14,13])
        self.assertEqual(rows.n.tolist(), [47,47])

    def test_cross_validation(self):
        for prefix in ['fold-', 'grouped-']:
            rows = self.metrics[self.metrics.split.str.startswith(prefix)]
            self.assertEqual(rows.groupby('model').n.sum().tolist(), [185,185])

    def test_dashboard(self):
        page = (a.ROOT/'dashboard.html').read_text(encoding='utf8')
        self.assertNotIn('__ROWS__', page)
        self.assertNotIn('__METRICS__', page)
        self.assertEqual(page.count('"Country_code":'),185)
