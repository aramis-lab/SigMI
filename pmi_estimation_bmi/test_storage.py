"""storage migration must preserve partial progress and never touch fitted models."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from pmi_estimation_bmi.consolidate import consolidate_fit
from pmi_estimation_bmi.integration_store import read_integrations, write_integrations
from pmi_estimation_bmi.schedule import fit_schedule


class StorageTests(unittest.TestCase):
    def test_lossless_partial_migration_and_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / 'integration'
            legacy.mkdir()
            critic = root / 'critic.eqx'
            critic.write_bytes(b'unchanged trained model')
            original = critic.stat().st_mtime_ns
            rows = {f'n{n}_seed{s}': dict(n_points=n, evaluation_seed=s, estimate=n/17+s)
                    for n, s in ((8, 0), (8, 1), (16, 0))}
            for key, row in rows.items():
                (legacy / f'{key}.json').write_text(json.dumps(row))
            self.assertEqual(consolidate_fit(root), 3)
            self.assertEqual(read_integrations(root / 'integration.json'), rows)
            self.assertFalse(legacy.exists())
            self.assertEqual(consolidate_fit(root), 0)
            rows['n16_seed1'] = dict(n_points=16, evaluation_seed=1, estimate=.5)
            write_integrations(root / 'integration.json', rows)
            self.assertEqual(read_integrations(root / 'integration.json'), rows)
            self.assertEqual(critic.read_bytes(), b'unchanged trained model')
            self.assertEqual(critic.stat().st_mtime_ns, original)

    def test_interrupted_migration_and_conflicting_duplicate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / 'integration'
            legacy.mkdir()
            row = dict(n_points=8, evaluation_seed=0, estimate=.25)
            old = legacy / 'n8_seed0.json'
            old.write_text(json.dumps(row))
            write_integrations(root / 'integration.json', {'n8_seed0': row})
            self.assertEqual(consolidate_fit(root), 1)
            legacy.mkdir()
            old.write_text(json.dumps(dict(row, estimate=.5)))
            with self.assertRaises(AssertionError):
                consolidate_fit(root)
            self.assertTrue(old.exists())
            self.assertEqual(read_integrations(root / 'integration.json')['n8_seed0'], row)

    def test_reduced_schedule(self):
        cfg = SimpleNamespace(batch_sizes=[16,32,64,128,256], baseline_batch_size=256,
            methods=['sigmi','infonce_representation','infonce','nwj'],
            batch_sweep_methods=['sigmi','infonce_representation'])
        fits = list(fit_schedule(cfg))
        self.assertEqual(len(fits), 12)
        self.assertEqual([b for b, m in fits if m == 'nwj'], [256])
        self.assertEqual([b for b, m in fits if m == 'infonce_representation'], cfg.batch_sizes)


if __name__ == '__main__':
    unittest.main()
