"""Independent arithmetic examples for paired source-group resampling."""

import unittest
from documentation_eval import analysis


class AnalysisTests(unittest.TestCase):
    def test_group_resampling_retains_micro_denominators(self):
        refs = [{'id': 'a', 'group': 'A', 'text': 'a'},
                {'id': 'b', 'group': 'B', 'text': 'abcd'}]
        old = [{'id': 'a', 'text': 'b'}, {'id': 'b', 'text': 'abcd'}]
        new = [{'id': 'a', 'text': 'a'}, {'id': 'b', 'text': 'abcd'}]
        report = analysis.paired_bootstrap(refs, old, new, resamples=100, seed=7)
        self.assertEqual(report['point_estimates']['cer_difference_percent'], -20.0)
        # Sampling A,A gives -100%; B,B gives 0%, not mean utterance CER.
        self.assertEqual(report['intervals_95']['cer_difference_percent'], [-100.0, 0.0])
        self.assertEqual(report['point_estimates']['harmful_revision_percent'], 0.0)
        self.assertEqual(report['n_groups'], 2)

    def test_one_group_has_an_explicit_unsupported_interval(self):
        refs = [{'id': 'a', 'group': 'A', 'text': 'a'}]
        preds = [{'id': 'a', 'text': 'a'}]
        report = analysis.paired_bootstrap(refs, preds, preds, resamples=100, seed=7)
        self.assertIsNone(report['intervals_95'])
        self.assertEqual(report['uncertainty_status'], 'unsupported_single_group')

    def test_unpaired_ids_stop_before_interval(self):
        refs = [{'id': 'a', 'group': 'A', 'text': 'a'}]
        with self.assertRaisesRegex(ValueError, 'cohort'):
            analysis.paired_bootstrap(refs, [{'id': 'a', 'text': 'a'}],
                                     [{'id': 'other', 'text': 'a'}], resamples=100, seed=7)

    def test_harmful_revision_denominator_is_all_paired_units(self):
        refs = [{'id': 'a', 'group': 'A', 'text': 'a'},
                {'id': 'b', 'group': 'B', 'text': 'abc'}]
        old = [{'id': 'a', 'text': 'a'}, {'id': 'b', 'text': 'abc'}]
        new = [{'id': 'a', 'text': 'b'}, {'id': 'b', 'text': 'abc'}]
        report = analysis.paired_bootstrap(refs, old, new, resamples=100, seed=7)
        self.assertEqual(report['point_estimates']['harmful_revision_percent'], 50.0)
        self.assertEqual(report['point_estimates']['cer_difference_percent'], 25.0)
        self.assertEqual(report['intervals_95']['harmful_revision_percent'], [0.0, 100.0])

    def test_resampling_is_reproducible_and_requires_explicit_integer_seed(self):
        refs = [{'id': 'a', 'group': 'A', 'text': 'a'},
                {'id': 'b', 'group': 'B', 'text': 'b'}]
        pred = [{'id': 'a', 'text': 'a'}, {'id': 'b', 'text': 'b'}]
        first = analysis.paired_bootstrap(refs, pred, pred, resamples=100, seed=3)
        self.assertEqual(first, analysis.paired_bootstrap(refs, pred, pred, resamples=100, seed=3))
        with self.assertRaises(ValueError):
            analysis.paired_bootstrap(refs, pred, pred, resamples=0, seed=3)
        with self.assertRaises(ValueError):
            analysis.paired_bootstrap(refs, pred, pred, resamples=100, seed=None)


if __name__ == '__main__':
    unittest.main()
