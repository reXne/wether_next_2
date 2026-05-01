"""Query and snippet builders for official WeatherNext 2 data surfaces."""

from __future__ import annotations

import json
from dataclasses import asdict

from .constants import EARTH_ENGINE_COLLECTION, GCS_ZARR_URI, MODEL_CARD, OFFICIAL_LINKS
from .validation import (
    validate_ensemble_member,
    validate_forecast_hour,
    validate_iso8601_z,
    validate_sql_identifier,
    validate_table_name,
    validate_variable,
)


def model_metadata_json() -> str:
    payload = {
        "model": asdict(MODEL_CARD),
        "official_links": OFFICIAL_LINKS,
        "scope": (
            "This repository consumes WeatherNext 2 outputs through official Google surfaces "
            "and provides a local toy model for education; it does not contain Google weights."
        ),
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def build_bigquery_sql(
    *,
    table: str,
    variable: str,
    start_time: str,
    forecast_hour: int,
    ensemble_member: int,
    limit: int = 100,
) -> str:
    """Build a conservative BigQuery SQL template for a subscribed WeatherNext 2 table."""

    table = validate_table_name(table)
    variable = validate_variable(variable)
    start_time = validate_iso8601_z(start_time)
    forecast_hour = validate_forecast_hour(forecast_hour)
    ensemble_member = validate_ensemble_member(ensemble_member)
    if limit <= 0 or limit > 100000:
        raise ValueError("limit must be between 1 and 100000")

    return f"""-- WeatherNext 2 BigQuery starter query.
-- Replace `{table}` with the Analytics Hub subscription table in your project if needed.
-- The official table suffix is `{MODEL_CARD.bigquery_table_suffix}`.
SELECT
  start_time,
  end_time,
  forecast_hour,
  ensemble_member,
  `{variable}` AS value
FROM `{table}`
WHERE CAST(start_time AS TIMESTAMP) = TIMESTAMP("{start_time}")
  AND CAST(forecast_hour AS INT64) = {forecast_hour}
  AND CAST(ensemble_member AS STRING) = "{ensemble_member}"
LIMIT {limit};"""


def build_bigquery_schema_sql(*, project: str, dataset: str, table_name: str = "weathernext_2_0_0") -> str:
    """Build an INFORMATION_SCHEMA query to inspect a subscribed table."""

    project = validate_sql_identifier(project)
    dataset = validate_sql_identifier(dataset)
    table_name = validate_sql_identifier(table_name)
    return f"""-- Inspect the schema of your WeatherNext 2 Analytics Hub subscription.
SELECT
  table_name,
  column_name,
  data_type,
  is_nullable
FROM `{project}.{dataset}.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name = "{table_name}"
ORDER BY ordinal_position;"""


def build_earth_engine_snippet(
    *,
    variable: str,
    start_time: str,
    forecast_hour: int,
    ensemble_member: int,
    min_value: float | None = None,
    max_value: float | None = None,
) -> str:
    """Build a JavaScript snippet for the Earth Engine Code Editor."""

    variable = validate_variable(variable)
    start_time = validate_iso8601_z(start_time)
    forecast_hour = validate_forecast_hour(forecast_hour)
    ensemble_member = validate_ensemble_member(ensemble_member)

    vis_min = 220 if min_value is None and variable.endswith("temperature") else min_value
    vis_max = 320 if max_value is None and variable.endswith("temperature") else max_value
    if vis_min is None:
        vis_min = 0
    if vis_max is None:
        vis_max = 1

    return f"""// WeatherNext 2 Earth Engine starter snippet.
// Paste this into https://code.earthengine.google.com after you have dataset access.
var dataset = ee.ImageCollection('{EARTH_ENGINE_COLLECTION}')
  .filter(ee.Filter.date('{start_time}', ee.Date('{start_time}').advance(1, 'minute')))
  .filter(ee.Filter.eq('ensemble_member', '{ensemble_member}'))
  .filter(ee.Filter.eq('forecast_hour', {forecast_hour}));

var image = dataset.select('{variable}').first();
var visParams = {{
  min: {vis_min},
  max: {vis_max},
  palette: ['darkblue', 'blue', 'cyan', 'green', 'yellow', 'orange', 'red', 'darkred']
}};

Map.setCenter(-70.66, -33.45, 4);
Map.addLayer(image, visParams, '{variable}');
"""


def build_gcs_xarray_snippet() -> str:
    """Return a Python snippet for reading the official Zarr bucket."""

    return f'''"""WeatherNext 2 GCS/Zarr starter.

Requires:
  python -m pip install xarray zarr gcsfs
  Google access to {GCS_ZARR_URI}
"""

import xarray as xr

ds = xr.open_zarr("{GCS_ZARR_URI}", storage_options={{"token": "google_default"}})
print(ds)
'''


def build_vertex_config(
    *,
    forecast_init_time: str,
    output_gcs_uri: str,
    horizon_hours: int = 240,
    num_samples: int = 64,
    enable_hourly_prediction: bool = False,
) -> str:
    """Build a portable JSON config for the WeatherNext 2 Vertex AI EAP workflow."""

    forecast_init_time = validate_iso8601_z(forecast_init_time)
    if horizon_hours <= 0 or horizon_hours > 15 * 24:
        raise ValueError("horizon_hours must be between 1 and 360")
    if num_samples <= 0 or num_samples % 4 != 0:
        raise ValueError("num_samples must be positive and divisible by 4")
    if not output_gcs_uri.startswith("gs://"):
        raise ValueError("output_gcs_uri must start with gs://")

    payload = {
        "model": "WeatherNext 2",
        "interface": "Vertex AI EAP custom inference job",
        "forecast_init_time": forecast_init_time,
        "horizon_hours": horizon_hours,
        "num_samples": num_samples,
        "enable_hourly_prediction": enable_hourly_prediction,
        "output_gcs_uri": output_gcs_uri,
        "notes": [
            "Only available after WeatherNext 2 EAP approval and allowlisting.",
            "The official workflow submits a Vertex AI CustomContainerTrainingJob.",
            "Outputs are written as Zarr files to the configured GCS bucket.",
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True)
