"""Frozen-population and evidence-definition checks; no hardware dependencies."""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('release_results',ROOT/'scripts/reproduce_results.py')
results=importlib.util.module_from_spec(spec);spec.loader.exec_module(results)

class PreservedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=results.report()

    def test_final_phase1_population(self):
        self.assertEqual(self.data['phase1_endpoint_rows'],794)

    def test_phase1_group_denominators(self):
        groups=self.data['phase1_terminal_statistics']
        self.assertEqual(len(groups),16)
        for row in groups:
            expected=48 if row['family']=='cube' and row['architecture'] in ['A6','A7','A8'] else 50
            self.assertEqual(row['n'],expected,(row['family'],row['architecture']))

    def test_selected_a8_centroid_values_match_thesis_rounding(self):
        values={row['family']:row['centroid_px_mean'] for row in self.data['phase1_terminal_statistics'] if row['architecture']=='A8'}
        self.assertAlmostEqual(values['cube'],3.50,delta=.005)
        self.assertAlmostEqual(values['cuboid'],4.65,delta=.005)

    def test_cube_a2_last_valid_reporting_policy_is_explicit(self):
        row=next(x for x in self.data['phase1_terminal_statistics'] if x['family']=='cube' and x['architecture']=='A2')
        self.assertEqual(row['n'],50)
        self.assertEqual(row['last_valid_before_failed_terminal_capture_n'],2)
        self.assertAlmostEqual(row['centroid_px_mean'],22.64,delta=.005)

    def test_phase2_identity_and_numerical_outcomes(self):
        row=self.data['phase2_numerical']
        self.assertEqual((row['configurations'],row['a6_strict_completions'],row['a8_admissions'],row['native_local_convergences'],row['numerical_acceptances']),(100,90,10,2,93))

    def test_operational_summary_is_separate(self):
        self.assertEqual(self.data['phase2_reported_operational']['reported_operational_successes'],97)
        self.assertNotIn('operational_successes',self.data['phase2_numerical'])

    def test_nine_physical_means(self):
        row=self.data['physical_selected']
        self.assertEqual(row['selected_executions'],9)
        self.assertAlmostEqual(row['centroid_px_mean'],3.84,delta=.005)
        self.assertAlmostEqual(row['area_percent_mean'],4.07,delta=.005)
        self.assertAlmostEqual(row['orientation_deg_mean'],.73,delta=.005)
        self.assertFalse(row['population_success_rate_estimated'])
        self.assertFalse(row['independent_metric_object_lift_measured'])

    def test_duplicate_phase2_identity_is_rejected(self):
        rows=results.read_rows('results/simulation/phase2_cases.csv')
        with self.assertRaises(ValueError):results.phase2_counts(rows+[rows[0]])

    def test_numerical_route_inconsistency_is_rejected(self):
        rows=results.read_rows('results/simulation/phase2_cases.csv')
        rows[0]['formal_pipeline_success']='False' if rows[0]['formal_pipeline_success']=='True' else 'True'
        with self.assertRaises(ValueError):results.phase2_counts(rows)

if __name__=='__main__':unittest.main()
