"""Reproducible educational implementation inspired by WeatherNext 2.

This module is not a reimplementation of Google's production model. It is a compact,
fully local model that mirrors several public ideas:

* global gridded state variables,
* autoregressive medium-range rollout,
* learned marginal one-step dynamics,
* ensemble forecasts,
* low-dimensional function-space noise for spatially coherent perturbations.

The implementation is deliberately small enough to read in one sitting and runs with only NumPy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


MINI_VARIABLES = (
    "2m_temperature",
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "specific_humidity",
    "total_precipitation_6hr",
)

VARIABLE_UNITS = {
    "2m_temperature": "K",
    "mean_sea_level_pressure": "Pa",
    "10m_u_component_of_wind": "m/s",
    "10m_v_component_of_wind": "m/s",
    "specific_humidity": "kg/kg",
    "total_precipitation_6hr": "m",
}

TEMP, PRESSURE, U_WIND, V_WIND, HUMIDITY, PRECIP = range(len(MINI_VARIABLES))


@dataclass(frozen=True)
class MiniWeatherNextConfig:
    lat_points: int = 18
    lon_points: int = 36
    step_hours: int = 6
    ridge: float = 1e-3
    noise_basis: int = 8
    coefficient_noise: float = 0.015
    seed: int = 42


@dataclass(frozen=True)
class TrainingConfig:
    sequences: int = 24
    steps: int = 10
    process_noise: float = 0.03
    seed: int = 123


def create_grid(config: MiniWeatherNextConfig) -> tuple[np.ndarray, np.ndarray]:
    """Create a reduced global-ish latitude/longitude grid."""

    lats = np.linspace(-70.0, 70.0, config.lat_points)
    lons = np.linspace(-180.0, 180.0, config.lon_points, endpoint=False)
    return lats, lons


def _mesh(lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    return lat_grid, lon_grid


def _laplacian(field: np.ndarray) -> np.ndarray:
    return (
        np.roll(field, 1, axis=-2)
        + np.roll(field, -1, axis=-2)
        + np.roll(field, 1, axis=-1)
        + np.roll(field, -1, axis=-1)
        - 4.0 * field
    )


def _grad_x(field: np.ndarray) -> np.ndarray:
    return 0.5 * (np.roll(field, -1, axis=-1) - np.roll(field, 1, axis=-1))


def _grad_y(field: np.ndarray) -> np.ndarray:
    return 0.5 * (np.roll(field, -1, axis=-2) - np.roll(field, 1, axis=-2))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def initial_state(
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    seed: int = 0,
    perturbation_scale: float = 1.0,
) -> np.ndarray:
    """Create a physically plausible synthetic initial weather state."""

    rng = np.random.default_rng(seed)
    lat_grid, lon_grid = _mesh(lats, lons)
    lat_rad = np.deg2rad(lat_grid)
    lon_rad = np.deg2rad(lon_grid)

    planetary_wave = np.sin(2.0 * lon_rad + 0.7 * np.sin(lat_rad))
    regional_wave = np.cos(3.0 * lon_rad - 1.4 * lat_rad)
    smooth_noise = _function_space_field(rng, lat_grid, lon_grid, basis_count=8)

    temp = 292.0 - 0.45 * np.abs(lat_grid) + 4.0 * planetary_wave + 0.8 * smooth_noise
    pressure = 101200.0 + 520.0 * np.cos(2.0 * lat_rad) - 330.0 * regional_wave
    u = 7.0 * np.sin(2.0 * lat_rad) + 1.2 * np.cos(lon_rad)
    v = 2.5 * np.sin(lon_rad - lat_rad)
    humidity = 0.010 + 0.006 * np.cos(lat_rad) + 0.0015 * regional_wave
    humidity = np.clip(humidity + 0.0006 * smooth_noise, 0.001, 0.025)
    precip = _diagnose_precipitation(temp, humidity)

    state = np.stack([temp, pressure, u, v, humidity, precip])
    if perturbation_scale > 0:
        perturb = _function_space_field(rng, lat_grid, lon_grid, basis_count=8)
        state[TEMP] += perturbation_scale * 0.8 * perturb
        state[PRESSURE] += perturbation_scale * 80.0 * perturb
        state[HUMIDITY] = np.clip(state[HUMIDITY] + perturbation_scale * 0.0003 * perturb, 0.001, 0.025)
    return _clip_state(state)


def _diagnose_precipitation(temp: np.ndarray, humidity: np.ndarray) -> np.ndarray:
    saturation_proxy = _sigmoid((humidity - 0.0135) / 0.0018)
    warm_cloud_proxy = _sigmoid((temp - 273.15) / 8.0)
    return 0.010 * saturation_proxy * warm_cloud_proxy


def _truth_step(
    state: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    rng: np.random.Generator,
    process_noise: float,
    step_index: int,
) -> np.ndarray:
    """Synthetic teacher dynamics used to train the educational model."""

    lat_grid, lon_grid = _mesh(lats, lons)
    lat_rad = np.deg2rad(lat_grid)
    lon_rad = np.deg2rad(lon_grid)
    temp, pressure, u, v, humidity, _ = state

    temp_adv = u * _grad_x(temp) + v * _grad_y(temp)
    humidity_adv = u * _grad_x(humidity) + v * _grad_y(humidity)
    pressure_grad_x = _grad_x(pressure) / 100.0
    pressure_grad_y = _grad_y(pressure) / 100.0
    diurnal_wave = np.sin(2.0 * np.pi * (step_index % 4) / 4.0)

    next_temp = (
        temp
        + 0.055 * _laplacian(temp)
        - 0.010 * temp_adv
        + 0.16 * diurnal_wave * np.cos(lat_rad)
        + 0.06 * np.sin(lon_rad + 0.2 * step_index)
    )
    next_pressure = (
        pressure
        + 0.035 * _laplacian(pressure)
        - 1.8 * (_grad_x(u) + _grad_y(v))
        + 5.0 * np.sin(2.0 * lon_rad + 0.3 * step_index)
    )
    next_u = u + 0.070 * _laplacian(u) - 0.010 * pressure_grad_x + 0.010 * np.sin(lat_rad)
    next_v = v + 0.070 * _laplacian(v) - 0.010 * pressure_grad_y + 0.008 * np.cos(lon_rad)
    next_humidity = (
        humidity
        + 0.040 * _laplacian(humidity)
        - 0.004 * humidity_adv
        + 0.00007 * np.cos(lat_rad)
        - 0.00005 * (next_temp - 285.0) / 15.0
    )

    if process_noise > 0:
        shared = _function_space_field(rng, lat_grid, lon_grid, basis_count=8)
        next_temp += process_noise * 0.35 * shared
        next_pressure += process_noise * 30.0 * shared
        next_u += process_noise * 0.08 * shared
        next_v += process_noise * 0.08 * shared
        next_humidity += process_noise * 0.00008 * shared

    next_precip = _diagnose_precipitation(next_temp, next_humidity)
    return _clip_state(np.stack([next_temp, next_pressure, next_u, next_v, next_humidity, next_precip]))


def generate_synthetic_training_data(
    model_config: MiniWeatherNextConfig,
    training_config: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate reproducible training trajectories from synthetic teacher dynamics."""

    lats, lons = create_grid(model_config)
    rng = np.random.default_rng(training_config.seed)
    trajectories = []
    for sequence in range(training_config.sequences):
        state = initial_state(
            lats,
            lons,
            seed=int(rng.integers(0, 1_000_000)),
            perturbation_scale=1.0 + 0.05 * sequence,
        )
        states = [state]
        for step_index in range(training_config.steps):
            state = _truth_step(
                state,
                lats,
                lons,
                rng=rng,
                process_noise=training_config.process_noise,
                step_index=step_index,
            )
            states.append(state)
        trajectories.append(np.stack(states))
    return np.stack(trajectories), lats, lons


def _position_features(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_grid, lon_grid = _mesh(lats, lons)
    lat_rad = np.deg2rad(lat_grid)
    lon_rad = np.deg2rad(lon_grid)
    features = np.stack(
        [
            np.ones_like(lat_grid),
            np.sin(lat_rad),
            np.cos(lat_rad),
            np.sin(lon_rad),
            np.cos(lon_rad),
        ],
        axis=0,
    )
    return features


def _raw_features(state: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    fields = [field for field in state]
    fields.extend(_laplacian(field) for field in state)
    fields.extend(_grad_x(field) for field in state)
    fields.extend(_grad_y(field) for field in state)
    feature_stack = np.concatenate([_position_features(lats, lons), np.stack(fields, axis=0)], axis=0)
    return np.moveaxis(feature_stack, 0, -1).reshape(-1, feature_stack.shape[0])


def _flatten_delta(current: np.ndarray, next_state: np.ndarray) -> np.ndarray:
    delta = next_state - current
    return np.moveaxis(delta, 0, -1).reshape(-1, len(MINI_VARIABLES))


def _clip_state(state: np.ndarray) -> np.ndarray:
    clipped = np.array(state, copy=True)
    clipped[TEMP] = np.clip(clipped[TEMP], 190.0, 330.0)
    clipped[PRESSURE] = np.clip(clipped[PRESSURE], 85000.0, 108500.0)
    clipped[U_WIND] = np.clip(clipped[U_WIND], -80.0, 80.0)
    clipped[V_WIND] = np.clip(clipped[V_WIND], -80.0, 80.0)
    clipped[HUMIDITY] = np.clip(clipped[HUMIDITY], 0.0001, 0.035)
    clipped[PRECIP] = np.clip(clipped[PRECIP], 0.0, 0.2)
    return clipped


def _function_space_field(
    rng: np.random.Generator,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    *,
    basis_count: int,
) -> np.ndarray:
    lat_rad = np.deg2rad(lat_grid)
    lon_rad = np.deg2rad(lon_grid)
    basis = [
        np.sin(lat_rad),
        np.cos(lat_rad),
        np.sin(lon_rad),
        np.cos(lon_rad),
        np.sin(2.0 * lat_rad + lon_rad),
        np.cos(lat_rad - 2.0 * lon_rad),
        np.sin(3.0 * lon_rad + 0.5 * lat_rad),
        np.cos(2.0 * lat_rad - lon_rad),
    ]
    weights = rng.normal(size=min(basis_count, len(basis)))
    field = sum(weight * basis_field for weight, basis_field in zip(weights, basis))
    field = field - field.mean()
    std = field.std()
    if std > 0:
        field = field / std
    return field


class MiniWeatherNext2:
    """Tiny trainable model that produces WeatherNext-like ensemble rollouts."""

    def __init__(
        self,
        config: MiniWeatherNextConfig,
        coefficients: np.ndarray,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        residual_std: np.ndarray,
    ) -> None:
        self.config = config
        self.coefficients = coefficients
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.residual_std = residual_std

    @classmethod
    def fit(
        cls,
        trajectories: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        config: MiniWeatherNextConfig,
    ) -> "MiniWeatherNext2":
        """Fit one-step marginal dynamics with ridge regression."""

        if trajectories.ndim != 5:
            raise ValueError("trajectories must have shape sequence,time,variable,lat,lon")

        x_parts = []
        y_parts = []
        for sequence in trajectories:
            for t in range(sequence.shape[0] - 1):
                x_parts.append(_raw_features(sequence[t], lats, lons))
                y_parts.append(_flatten_delta(sequence[t], sequence[t + 1]))
        x = np.vstack(x_parts)
        y = np.vstack(y_parts)

        feature_mean = x.mean(axis=0)
        feature_std = x.std(axis=0)
        feature_std[feature_std < 1e-8] = 1.0
        x_scaled = (x - feature_mean) / feature_std

        ridge_matrix = config.ridge * np.eye(x_scaled.shape[1])
        gram = np.dot(x_scaled.T, x_scaled)
        target = np.dot(x_scaled.T, y)
        coefficients = np.linalg.solve(gram + ridge_matrix, target)
        residuals = y - np.dot(x_scaled, coefficients)
        if not np.isfinite(coefficients).all():
            raise FloatingPointError("training produced non-finite coefficients")
        residual_std = residuals.std(axis=0)
        residual_std = np.maximum(residual_std, np.array([0.02, 2.0, 0.01, 0.01, 1e-5, 1e-5]))
        return cls(config, coefficients, feature_mean, feature_std, residual_std)

    def predict_step(
        self,
        state: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        *,
        rng: np.random.Generator,
        stochastic: bool,
        member_coefficients: np.ndarray | None = None,
    ) -> np.ndarray:
        features = _raw_features(state, lats, lons)
        scaled = (features - self.feature_mean) / self.feature_std
        coefficients = self.coefficients if member_coefficients is None else member_coefficients
        delta = np.dot(scaled, coefficients)
        delta_fields = delta.reshape(len(lats), len(lons), len(MINI_VARIABLES))
        delta_fields = np.moveaxis(delta_fields, -1, 0)
        next_state = state + delta_fields

        if stochastic:
            lat_grid, lon_grid = _mesh(lats, lons)
            shared_field = _function_space_field(
                rng,
                lat_grid,
                lon_grid,
                basis_count=self.config.noise_basis,
            )
            variable_weights = rng.normal(size=len(MINI_VARIABLES))
            for variable_index, weight in enumerate(variable_weights):
                next_state[variable_index] += 0.75 * self.residual_std[variable_index] * weight * shared_field
            next_state[PRECIP] = _diagnose_precipitation(next_state[TEMP], next_state[HUMIDITY])

        return _clip_state(next_state)

    def rollout(
        self,
        initial: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        *,
        horizon_hours: int,
        members: int = 16,
        seed: int | None = None,
        stochastic: bool = True,
    ) -> np.ndarray:
        """Roll out an ensemble forecast.

        Returns an array with shape:
        (members, steps + 1, variables, lat, lon).
        """

        if horizon_hours < 0 or horizon_hours % self.config.step_hours != 0:
            raise ValueError(f"horizon_hours must be a non-negative multiple of {self.config.step_hours}")
        if members <= 0:
            raise ValueError("members must be positive")

        steps = horizon_hours // self.config.step_hours
        root_rng = np.random.default_rng(self.config.seed if seed is None else seed)
        ensemble = []
        for _ in range(members):
            member_rng = np.random.default_rng(int(root_rng.integers(0, 1_000_000_000)))
            if stochastic:
                coefficient_scale = self.config.coefficient_noise
                member_coefficients = self.coefficients + member_rng.normal(
                    scale=coefficient_scale * (np.abs(self.coefficients) + 1e-6),
                    size=self.coefficients.shape,
                )
            else:
                member_coefficients = self.coefficients
            state = np.array(initial, copy=True)
            states = [state]
            for _step in range(steps):
                state = self.predict_step(
                    state,
                    lats,
                    lons,
                    rng=member_rng,
                    stochastic=stochastic,
                    member_coefficients=member_coefficients,
                )
                states.append(state)
            ensemble.append(np.stack(states))
        return np.stack(ensemble)

    def save(self, path: str | Path) -> None:
        metadata = {
            "config": asdict(self.config),
            "variables": MINI_VARIABLES,
            "units": VARIABLE_UNITS,
        }
        np.savez_compressed(
            path,
            coefficients=self.coefficients,
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
            residual_std=self.residual_std,
            metadata=json.dumps(metadata),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MiniWeatherNext2":
        with np.load(path) as data:
            metadata = json.loads(str(data["metadata"]))
            config = MiniWeatherNextConfig(**metadata["config"])
            return cls(
                config=config,
                coefficients=data["coefficients"],
                feature_mean=data["feature_mean"],
                feature_std=data["feature_std"],
                residual_std=data["residual_std"],
            )


def train_reproducible_mini_model(
    *,
    model_config: MiniWeatherNextConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> tuple[MiniWeatherNext2, np.ndarray, np.ndarray]:
    """Convenience helper used by the CLI and tests."""

    model_config = model_config or MiniWeatherNextConfig()
    training_config = training_config or TrainingConfig()
    trajectories, lats, lons = generate_synthetic_training_data(model_config, training_config)
    model = MiniWeatherNext2.fit(trajectories, lats, lons, model_config)
    return model, lats, lons


def extract_point_forecast(
    ensemble: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    latitude: float,
    longitude: float,
    step_hours: int,
) -> list[dict[str, float | int | str]]:
    lat_idx = int(np.argmin(np.abs(lats - latitude)))
    lon_idx = int(np.argmin(np.abs(lons - longitude)))
    rows: list[dict[str, float | int | str]] = []
    for member in range(ensemble.shape[0]):
        for step in range(ensemble.shape[1]):
            for variable_index, variable_name in enumerate(MINI_VARIABLES):
                rows.append(
                    {
                        "ensemble_member": member,
                        "forecast_hour": step * step_hours,
                        "latitude": float(lats[lat_idx]),
                        "longitude": float(lons[lon_idx]),
                        "variable": variable_name,
                        "unit": VARIABLE_UNITS[variable_name],
                        "value": float(ensemble[member, step, variable_index, lat_idx, lon_idx]),
                    }
                )
    return rows


def summarize_rows(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    grouped: dict[tuple[int, str], list[float]] = {}
    for row in rows:
        key = (int(row["forecast_hour"]), str(row["variable"]))
        grouped.setdefault(key, []).append(float(row["value"]))
    summaries = []
    for (forecast_hour, variable), values in sorted(grouped.items()):
        array = np.array(values, dtype=float)
        summaries.append(
            {
                "forecast_hour": forecast_hour,
                "variable": variable,
                "mean": float(array.mean()),
                "p10": float(np.quantile(array, 0.10)),
                "p50": float(np.quantile(array, 0.50)),
                "p90": float(np.quantile(array, 0.90)),
                "spread": float(array.std(ddof=0)),
            }
        )
    return summaries
