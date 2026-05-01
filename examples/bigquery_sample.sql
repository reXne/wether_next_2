-- WeatherNext 2 BigQuery example.
-- Replace project.dataset.weathernext_2_0_0 with your Analytics Hub subscription table.
SELECT
  start_time,
  end_time,
  forecast_hour,
  ensemble_member,
  `2m_temperature` AS value
FROM `project.dataset.weathernext_2_0_0`
WHERE CAST(start_time AS TIMESTAMP) = TIMESTAMP("2025-10-09T00:00:00Z")
  AND CAST(forecast_hour AS INT64) = 24
  AND CAST(ensemble_member AS STRING) = "8"
LIMIT 100;
