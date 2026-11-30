"""Numerical invariants, dependency boundaries and synthetic integration checks."""
import unittest
import numpy as np
from parcgan.metrics import (IndependentSymptomReference, candidate_alignment,
                             detail_consistency, harmonic_ltcs, mmd_biased,
                             novelty_component, support_validity)
from parcgan.ltcs import frozen_schedules, validate_independent_roles
from parcgan.statistics import crossed_paired_bootstrap, holm_adjust
from parcgan.quality import fid_from_features, kid_unbiased
from interfaces.generator import PaRCGenerator


class EvaluationTests(unittest.TestCase):
    def test_support_keeps_outside_leaf_penalty_and_absence(self):
        leaf = np.array([[1., 0.], [0., 0.]])
        lesion = np.array([[1., 1.], [0., 0.]])
        self.assertAlmostEqual(float(support_validity(leaf, lesion, 1)), 1 / (2 + 1e-6))
        self.assertEqual(float(support_validity(leaf, np.zeros_like(leaf), 1)), 0.)
        alignment, leak = candidate_alignment(leaf, lesion)
        self.assertAlmostEqual(float(alignment + leak), 1.)

    def test_symptom_uses_empirical_class_cdf(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(12, 9))
        labels = np.repeat([0, 1], 6)
        ref = IndependentSymptomReference().fit(x, labels, list(range(12)))
        actual = ref.scores(x[:1], labels[:1])[0]
        distance = ref.prior.distance(x[:1], labels[:1])[0]
        self.assertEqual(actual, 1 - np.mean(ref.loo[labels == 0] <= distance))
        self.assertFalse(hasattr(ref.prior, 'sample'))

    def test_mmd_and_frozen_disjoint_schedules(self):
        x = np.random.default_rng(1).normal(size=(20, 4))
        self.assertAlmostEqual(mmd_biased(x, x, 1), 0.)
        a, b = frozen_schedules(20, 5, 8, 10, 22), frozen_schedules(20, 5, 8, 10, 22)
        np.testing.assert_array_equal(a['gr_reference'], b['gr_reference'])
        for indices in a['rr_reference']:
            self.assertFalse(set(indices[:5]) & set(indices[5:]))
        detail = detail_consistency(x[:10], x, 5, 8, 10, 22, 1.)
        self.assertTrue(0 <= detail['score'] <= 1)
        with self.assertRaises(ValueError):
            detail_consistency(x[:2], x, 5, 8, 10, 22, 1.)

    def test_novelty_and_harmonic_epsilon_convention(self):
        distances = np.arange(1, 21) / 20
        score = novelty_component(distances, distances)
        self.assertAlmostEqual(score['duplicate_ratio'], .05)
        self.assertAlmostEqual(float(harmonic_ltcs([.5] * 4)), .5)
        self.assertLess(float(harmonic_ltcs([0, 1, 1, 1])), 4.1e-6)

    def test_crossed_bootstrap_identical_methods_zero_delta(self):
        labels = np.tile([0, 1], 4)
        predictions = np.broadcast_to(labels, (3, 2, 8))
        result = crossed_paired_bootstrap(labels, predictions, predictions, np.repeat(np.arange(4), 2), 25, 9, 2)
        self.assertEqual(result['ci95'], [0., 0.])
        self.assertEqual(result['p_two_sided'], 1.)
        np.testing.assert_array_equal(result['draws'], np.zeros(25))

    def test_holm_unsorted_known_family(self):
        np.testing.assert_allclose(holm_adjust([.03, .001, .02]), [.04, .003, .04])
        with self.assertRaises(ValueError):
            holm_adjust([np.nan])

    def test_quality_self_distance_and_unbiased_kid(self):
        x = np.random.default_rng(7).normal(size=(8, 3))
        self.assertAlmostEqual(fid_from_features(x, x), 0., places=10)
        self.assertLess(kid_unbiased(x, x), 0.)

    def test_roles_detect_leaf_group_leakage(self):
        a = [{'partition': 'eval-dev', 'sha256': 'a', 'leaf_group_id': 'same'}]
        b = [{'partition': 'metric-ref', 'sha256': 'b', 'leaf_group_id': 'same'}]
        with self.assertRaises(ValueError):
            validate_independent_roles(a, b)

    def test_generator_is_nonfunctional(self):
        with self.assertRaises(NotImplementedError):
            PaRCGenerator().forward(None, None, None, None, None, None)

    def test_demo_is_deterministic_and_retains_missing_lesion(self):
        import json
        from pathlib import Path
        from demo_evaluation import run
        config = json.loads((Path(__file__).resolve().parents[1] / 'configs/demo.json').read_text())
        config['bootstrap']['replicates'] = 10
        a, b = run(config), run(config)
        self.assertEqual(a, b)
        self.assertEqual(sum(v['absent_lesion_outputs'] for v in a['ltcs']['per_class'].values()), 1)
        self.assertTrue(0 <= a['ltcs']['macro_ltcs'] <= 1)
        json.dumps(a, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
