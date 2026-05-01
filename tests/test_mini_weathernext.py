import tempfile
import unittest
from pathlib import Path

import numpy as np

from weathernext2_starter.mini_weathernext import (
    MINI_VARIABLES,
    MiniWeatherNext2,
    MiniWeatherNextConfig,
    TrainingConfig,
    create_grid,
    extract_point_forecast,
    generate_synthetic_training_data,
    initial_state,
    summarize_rows,
    train_reproducible_mini_model,
)


class MiniWeatherNextTests(unittest.TestCase):
    def test_training_and_rollout_shapes(self):
        model_config = MiniWeatherNextConfig(lat_points=6, lon_points=8, seed=5)
        training_config = TrainingConfig(sequences=3, steps=3, seed=9)
        model, lats, lons = train_reproducible_mini_model(
            model_config=model_config,
            training_config=training_config,
        )
        init = initial_state(lats, lons, seed=10)
        ensemble = model.rollout(init, lats, lons, horizon_hours=12, members=4, seed=11)
        self.assertEqual(ensemble.shape, (4, 3, len(MINI_VARIABLES), 6, 8))
        self.assertTrue(np.isfinite(ensemble).all())

    def test_training_is_reproducible(self):
        model_config = MiniWeatherNextConfig(lat_points=5, lon_points=7, seed=1)
        training_config = TrainingConfig(sequences=2, steps=2, seed=2)
        first, _, _ = train_reproducible_mini_model(model_config=model_config, training_config=training_config)
        second, _, _ = train_reproducible_mini_model(model_config=model_config, training_config=training_config)
        self.assertTrue(np.allclose(first.coefficients, second.coefficients))
        self.assertTrue(np.allclose(first.residual_std, second.residual_std))

    def test_save_and_load_preserves_forecast(self):
        model_config = MiniWeatherNextConfig(lat_points=5, lon_points=6, seed=4)
        training_config = TrainingConfig(sequences=2, steps=2, seed=8)
        model, lats, lons = train_reproducible_mini_model(
            model_config=model_config,
            training_config=training_config,
        )
        init = initial_state(lats, lons, seed=12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mini.npz"
            model.save(path)
            loaded = MiniWeatherNext2.load(path)
        expected = model.rollout(init, lats, lons, horizon_hours=6, members=2, seed=99)
        actual = loaded.rollout(init, lats, lons, horizon_hours=6, members=2, seed=99)
        self.assertTrue(np.allclose(expected, actual))

    def test_extract_and_summarize_point_forecast(self):
        model_config = MiniWeatherNextConfig(lat_points=4, lon_points=5, seed=3)
        trajectories, lats, lons = generate_synthetic_training_data(
            model_config,
            TrainingConfig(sequences=2, steps=2, seed=4),
        )
        model = MiniWeatherNext2.fit(trajectories, lats, lons, model_config)
        ensemble = model.rollout(trajectories[0, 0], lats, lons, horizon_hours=6, members=3, seed=5)
        rows = extract_point_forecast(
            ensemble,
            lats,
            lons,
            latitude=0.0,
            longitude=0.0,
            step_hours=model_config.step_hours,
        )
        self.assertEqual(len(rows), 3 * 2 * len(MINI_VARIABLES))
        summaries = summarize_rows(rows)
        self.assertEqual(len(summaries), 2 * len(MINI_VARIABLES))


if __name__ == "__main__":
    unittest.main()
