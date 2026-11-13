import tempfile
from pathlib import Path
import unittest

import numpy as np

from baseline import energy_mwh, run_baseline


class BaselineTests(unittest.TestCase):
    def test_energy_units(self):
        # Two turbines producing 1 and 2 MW for two 60-second intervals = 0.1 MWh.
        self.assertAlmostEqual(energy_mwh([[1, 2], [1, 2]], 60), 0.1)
        self.assertEqual(energy_mwh([[0, 0]], 60), 0.0)

    def test_energy_rejects_invalid_inputs(self):
        for powers, dt in [([[1]], 0), ([[float("nan")]], 60), ([], 60)]:
            with self.assertRaises(ValueError):
                energy_mwh(powers, dt)

    def test_constant_wind_rollout_and_repeatability(self):
        with tempfile.TemporaryDirectory() as directory:
            first = run_baseline("Turb3_Row1", steps=3,
                                 output=Path(directory) / "first", plot=False)
            second = run_baseline("Turb3_Row1", steps=3,
                                  output=Path(directory) / "second", plot=False)
            self.assertEqual(first["energy_mwh"], second["energy_mwh"])
            self.assertEqual(first["yaw_travel_deg_total"], 0)
            self.assertEqual(first["floris_config_sha256"], second["floris_config_sha256"])
            # At 270 degrees the first turbine is upstream in this row.
            self.assertGreater(first["mean_turbine_power_mw"][0],
                               first["mean_turbine_power_mw"][1])
            rows = np.genfromtxt(Path(directory) / "first/trajectory.csv",
                                delimiter=",", names=True)
            self.assertAlmostEqual(rows["cumulative_energy_mwh"][-1], first["energy_mwh"])


if __name__ == "__main__":
    unittest.main()
