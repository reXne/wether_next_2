import unittest

import numpy as np

from weathernext2_starter.metrics import crps_ensemble
from weathernext2_starter.toy_fgn import ToyFGNConfig, generate_toy_ensemble, point_ensemble


class ToyFGNTests(unittest.TestCase):
    def test_toy_ensemble_shapes_are_stable(self):
        config = ToyFGNConfig(members=4, lat_points=5, lon_points=6, forecast_hour=24, seed=3)
        dataset = generate_toy_ensemble(config)
        self.assertEqual(dataset["2m_temperature"].shape, (4, 5, 6))
        self.assertEqual(dataset["mean_sea_level_pressure"].shape, (4, 5, 6))
        self.assertEqual(dataset["10m_wind_speed"].shape, (4, 5, 6))

    def test_point_ensemble_is_reproducible(self):
        config = ToyFGNConfig(members=4, forecast_hour=24, seed=11)
        first = point_ensemble(
            latitude=-33.45,
            longitude=-70.66,
            variable="2m_temperature",
            config=config,
        )
        second = point_ensemble(
            latitude=-33.45,
            longitude=-70.66,
            variable="2m_temperature",
            config=config,
        )
        self.assertEqual(first, second)

    def test_crps_perfect_single_member_is_zero(self):
        self.assertTrue(np.isclose(crps_ensemble(np.array([10.0]), 10.0), 0.0))


if __name__ == "__main__":
    unittest.main()
