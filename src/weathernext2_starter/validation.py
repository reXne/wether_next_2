"""Small validation helpers shared by CLI and query builders."""

from __future__ import annotations

import re
from datetime import datetime

from .constants import ALL_VARIABLES, HOURLY_VARIABLES

_TABLE_RE = re.compile(r"^[A-Za-z0-9_\-]+(\.[A-Za-z0-9_\-]+){2}$")
_SAFE_SQL_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def validate_table_name(table: str) -> str:
    """Validate a fully qualified BigQuery table: project.dataset.table."""

    if not _TABLE_RE.match(table):
        raise ValueError("BigQuery table must look like project.dataset.table")
    return table


def validate_sql_identifier(identifier: str) -> str:
    if not _SAFE_SQL_RE.match(identifier):
        raise ValueError(f"Unsafe SQL identifier: {identifier!r}")
    return identifier


def validate_variable(variable: str, *, hourly: bool = False) -> str:
    valid = HOURLY_VARIABLES if hourly else ALL_VARIABLES
    if variable not in valid:
        scope = "hourly WeatherNext 2" if hourly else "WeatherNext 2"
        raise ValueError(f"{variable!r} is not a known {scope} variable")
    return variable


def validate_forecast_hour(forecast_hour: int, *, hourly: bool = False) -> int:
    if forecast_hour < 0 or forecast_hour > 15 * 24:
        raise ValueError("forecast_hour must be between 0 and 360")
    step = 1 if hourly else 6
    if forecast_hour % step != 0:
        raise ValueError(f"forecast_hour must be a multiple of {step}")
    return forecast_hour


def validate_ensemble_member(ensemble_member: int) -> int:
    if ensemble_member < 0 or ensemble_member > 63:
        raise ValueError("WeatherNext 2 public datasets expose ensemble members 0..63")
    return ensemble_member


def validate_iso8601_z(value: str) -> str:
    if value.endswith("Z"):
        parseable = value[:-1] + "+00:00"
    else:
        parseable = value
    try:
        datetime.fromisoformat(parseable)
    except ValueError as exc:
        raise ValueError("Time must be ISO-8601, e.g. 2025-10-09T00:00:00Z") from exc
    return value
