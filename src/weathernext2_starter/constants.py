"""WeatherNext 2 public metadata used by this starter kit."""

from __future__ import annotations

from dataclasses import dataclass


EARTH_ENGINE_COLLECTION = "projects/gcp-public-data-weathernext/assets/weathernext_2_0_0"
BIGQUERY_TABLE_SUFFIX = "weathernext_2_0_0"
GCS_ZARR_URI = "gs://weathernext/weathernext_2_0_0/zarr"

PRESSURE_LEVELS_HPA = (
    1000,
    925,
    850,
    700,
    600,
    500,
    400,
    300,
    250,
    200,
    150,
    100,
    50,
)

SURFACE_VARIABLES = {
    "total_precipitation_6hr": "m",
    "mean_sea_level_pressure": "Pa",
    "2m_temperature": "K",
    "10m_u_component_of_wind": "m/s",
    "10m_v_component_of_wind": "m/s",
    "100m_u_component_of_wind": "m/s",
    "100m_v_component_of_wind": "m/s",
    "sea_surface_temperature": "K",
}

ATMOSPHERIC_VARIABLE_TEMPLATES = {
    "{level}_geopotential": "m^2/s^2",
    "{level}_specific_humidity": "kg/kg",
    "{level}_temperature": "K",
    "{level}_u_component_of_wind": "m/s",
    "{level}_v_component_of_wind": "m/s",
    "{level}_vertical_velocity": "Pa/s",
}

HOURLY_VARIABLES = {
    "300_geopotential": "m^2/s^2",
    "500_geopotential": "m^2/s^2",
    "300_temperature": "K",
    "500_temperature": "K",
    "1000_u_component_of_wind": "m/s",
    "1000_v_component_of_wind": "m/s",
    "100m_u_component_of_wind": "m/s",
    "100m_v_component_of_wind": "m/s",
    "10m_u_component_of_wind": "m/s",
    "10m_v_component_of_wind": "m/s",
    "2m_temperature": "K",
    "mean_sea_level_pressure": "Pa",
    "sea_surface_temperature": "K",
}


def build_atmospheric_variables() -> dict[str, str]:
    variables: dict[str, str] = {}
    for level in PRESSURE_LEVELS_HPA:
        for template, unit in ATMOSPHERIC_VARIABLE_TEMPLATES.items():
            variables[template.format(level=level)] = unit
    return variables


ALL_VARIABLES = {
    **SURFACE_VARIABLES,
    **build_atmospheric_variables(),
}


@dataclass(frozen=True)
class WeatherNextModelCard:
    name: str
    architecture: str
    spatial_resolution: str
    temporal_resolution: str
    forecast_initialization_utc: tuple[str, ...]
    horizon_days: int
    ensemble_members: int
    earth_engine_collection: str
    bigquery_table_suffix: str
    gcs_zarr_uri: str


MODEL_CARD = WeatherNextModelCard(
    name="WeatherNext 2",
    architecture="Functional Generative Network (FGN)",
    spatial_resolution="0.25 degrees global",
    temporal_resolution="6 hours in public forecast datasets; selected variables down to 1 hour on Vertex AI",
    forecast_initialization_utc=("00:00", "06:00", "12:00", "18:00"),
    horizon_days=15,
    ensemble_members=64,
    earth_engine_collection=EARTH_ENGINE_COLLECTION,
    bigquery_table_suffix=BIGQUERY_TABLE_SUFFIX,
    gcs_zarr_uri=GCS_ZARR_URI,
)


OFFICIAL_LINKS = {
    "overview": "https://deepmind.google/science/weathernext/",
    "developers": "https://developers.google.com/weathernext",
    "bigquery": "https://developers.google.com/weathernext/guides/bigquery",
    "earth_engine": (
        "https://developers.google.com/earth-engine/datasets/catalog/"
        "projects_gcp-public-data-weathernext_assets_weathernext_2_0_0"
    ),
    "gcs": "https://developers.google.com/weathernext/guides/gcs",
    "vertex": "https://developers.google.com/weathernext/guides/access-vmg",
}
