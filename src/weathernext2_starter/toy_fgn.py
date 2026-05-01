"""A tiny local analogue of WeatherNext 2's probabilistic ensemble idea.

This is intentionally not a weather model. It creates smooth, correlated fields from a
low-dimensional noise vector so users can inspect the mechanics of ensemble forecasts without
Google Cloud credentials.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


TOY_VARIABLES = ("2m_temperature", "mean_sea_level_pressure", "10m_wind_speed")


@dataclass(frozen=True)
class ToyFGNConfig:
    members: int = 16
    forecast_hour: int = 24
    lat_min: float = -60.0
    lat_max: float = 15.0
    lon_min: float = -95.0
    lon_max: float = -25.0
    lat_points: int = 40
    lon_points: int = 48
    seed: int = 7


def _basis_fields(lat_grid: np.ndarray, lon_grid: np.ndarray) -> list[np.ndarray]:
    lat_rad = np.deg2rad(lat_grid)
    lon_rad = np.deg2rad(lon_grid)
    return [
        np.sin(lat_rad),
        np.cos(lat_rad),
        np.sin(lon_rad),
        np.cos(lon_rad),
        np.sin(2 * lat_rad + lon_rad),
        np.cos(lat_rad - 2 * lon_rad),
    ]


def _smooth_noise(weights: np.ndarray, lat_grid: np.ndarray, lon_grid: np.ndarray) -> np.ndarray:
    basis = _basis_fields(lat_grid, lon_grid)
    field = sum(weight * basis_field for weight, basis_field in zip(weights, basis))
    field -= field.mean()
    scale = field.std()
    if scale > 0:
        field /= scale
    return field


def generate_toy_ensemble(config: ToyFGNConfig) -> dict[str, np.ndarray]:
    """Generate a small ensemble of synthetic forecast fields."""

    if config.members <= 0:
        raise ValueError("members must be positive")
    if config.forecast_hour < 0 or config.forecast_hour > 360:
        raise ValueError("forecast_hour must be between 0 and 360")

    rng = np.random.default_rng(config.seed)
    lats = np.linspace(config.lat_min, config.lat_max, config.lat_points)
    lons = np.linspace(config.lon_min, config.lon_max, config.lon_points)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    lead_days = config.forecast_hour / 24.0
    base_temp = 291.0 - 0.32 * np.abs(lat_grid) + 2.2 * np.sin(np.deg2rad(lon_grid + 72.0))
    base_pressure = 101325.0 + 420.0 * np.cos(np.deg2rad(lat_grid + 22.0))
    base_wind = 5.5 + 2.0 * np.sin(np.deg2rad(lat_grid * 1.7))

    temperature_members = []
    pressure_members = []
    wind_members = []
    for _ in range(config.members):
        functional_noise = _smooth_noise(rng.normal(size=6), lat_grid, lon_grid)
        second_noise = _smooth_noise(rng.normal(size=6), lat_grid, lon_grid)
        member_bias = rng.normal(scale=0.35)

        temperature_members.append(base_temp + 0.18 * lead_days + 1.4 * functional_noise + member_bias)
        pressure_members.append(base_pressure - 18.0 * lead_days + 155.0 * second_noise)
        wind_members.append(np.clip(base_wind + 0.35 * lead_days + 0.9 * functional_noise, 0.0, None))

    return {
        "latitude": lats,
        "longitude": lons,
        "2m_temperature": np.stack(temperature_members),
        "mean_sea_level_pressure": np.stack(pressure_members),
        "10m_wind_speed": np.stack(wind_members),
    }


def point_ensemble(
    *,
    latitude: float,
    longitude: float,
    variable: str,
    config: ToyFGNConfig,
) -> list[dict[str, float | int | str]]:
    """Extract all member values for the nearest grid point."""

    if variable not in TOY_VARIABLES:
        raise ValueError(f"variable must be one of: {', '.join(TOY_VARIABLES)}")
    dataset = generate_toy_ensemble(config)
    lats = dataset["latitude"]
    lons = dataset["longitude"]
    lat_idx = int(np.argmin(np.abs(lats - latitude)))
    lon_idx = int(np.argmin(np.abs(lons - longitude)))
    values = dataset[variable][:, lat_idx, lon_idx]

    return [
        {
            "ensemble_member": member,
            "forecast_hour": config.forecast_hour,
            "latitude": float(lats[lat_idx]),
            "longitude": float(lons[lon_idx]),
            "variable": variable,
            "value": float(value),
        }
        for member, value in enumerate(values)
    ]


def summarize_point(rows: list[dict[str, float | int | str]]) -> dict[str, float]:
    values = np.array([float(row["value"]) for row in rows], dtype=float)
    return {
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "spread": float(values.std(ddof=0)),
    }
