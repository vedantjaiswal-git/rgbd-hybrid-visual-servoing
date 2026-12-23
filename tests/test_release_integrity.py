"""Evidence and platform-portability regressions; never construct live interfaces."""
import ast
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('integrity_results', ROOT/'scripts/reproduce_results.py')
results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results)


class ReleaseIntegrityTests(unittest.TestCase):
    def test_all_submitted_phase1_statistics_and_phase2_geometry_counts(self):
        agreement = results.report()['submitted_table_agreement']
        self.assertEqual(agreement['status'], 'PASS')
        self.assertEqual(agreement['phase1_rounded_statistics_checked'], 96)
        self.assertEqual(agreement['phase2_geometry_rows_checked'], 8)

    def test_reported_manual_totals_are_separate_and_complete(self):
        rows = results.read_rows('results/simulation/thesis_table5_3_reported.csv')
        self.assertEqual(sum(int(r['n']) for r in rows), 100)
        self.assertEqual(sum(int(r['reported_operational_successes']) for r in rows), 97)
        self.assertEqual(sum(int(r['numerical_acceptances']) for r in rows), 93)

    def test_phase2_population_errors_agree_with_defence_slide_29(self):
        groups = {r['family']: r for r in results.report()['phase2_terminal_statistics']}
        for family, expected in [('all', (7.26, 8.24, 2.28)),
                                 ('cube', (5.64, 7.10, 1.53)),
                                 ('cuboid', (8.87, 9.38, 3.02))]:
            for metric, value in zip(['centroid_px_mean','area_percent_mean','orientation_deg_mean'], expected):
                self.assertAlmostEqual(groups[family][metric], value, delta=.005000001)

    def test_phase1_duplicate_is_rejected(self):
        rows = results.read_rows('results/simulation/phase1_endpoints.csv')
        with self.assertRaisesRegex(ValueError, 'Duplicate Phase 1'):
            results.phase1_statistics(rows + [rows[0]])

    def test_unrecognised_boolean_is_rejected(self):
        with self.assertRaises(ValueError):
            results.true('unavailable')

    def test_nonfinite_measurement_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            results.finite('nan')

    def test_nonadmitted_local_success_is_rejected(self):
        rows = results.read_rows('results/simulation/phase2_cases.csv')
        row = copy.deepcopy(next(r for r in rows if results.true(r['a6_strict_success'])))
        row['local_native_convergence'] = 'True'
        with self.assertRaisesRegex(ValueError, 'without admission'):
            results.phase2_counts([row])

    def test_output_path_cannot_overwrite_preserved_evidence(self):
        run = subprocess.run([sys.executable, '-B', str(ROOT/'scripts/reproduce_results.py'),
                              '--output', 'results'], capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 2)
        self.assertIn('preserved evidence cannot be overwritten', run.stderr)

    def test_actual_source_record_uses_portable_manifest_paths(self):
        # Exercise the real retained function without importing its OpenCV/platform stack.
        path = ROOT/'src/rgbd_servoing/robot/hybrid/frozen_source.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='source_record')
        module = ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
        namespace = dict(Path=Path, ROOT=ROOT, hashlib=hashlib)
        exec(compile(module,str(path),'exec'),namespace)
        manifest = json.loads((ROOT/'src/rgbd_servoing/robot/config/frozen_A6_A7_A8_source_manifest.json').read_text())
        self.assertEqual(len(manifest['sources']),30)
        for record in manifest['sources'].values():
            self.assertEqual(namespace['source_record'](ROOT/record['path']),record)
            self.assertNotIn('\\', record['path'])

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy unavailable: raw array not inspected')
    def test_measured_depth_arrays_are_finite_registered_samples(self):
        import numpy as np
        import struct
        for name in ['green','red']:
            folder = ROOT/'datasets/samples/depth_support'/name
            depth = np.load(folder/'depth.npy', allow_pickle=False)
            data = (folder/'rgb.png').read_bytes()
            self.assertEqual(data[:8], b'\x89PNG\r\n\x1a\n')
            width, height = struct.unpack('>II',data[16:24])
            self.assertEqual(depth.shape,(height,width))
            self.assertTrue(np.isfinite(depth).all())
            self.assertGreater((depth>0).sum(),0)


if __name__=='__main__':
    unittest.main()
