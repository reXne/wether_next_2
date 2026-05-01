-- Inspect your subscribed WeatherNext 2 BigQuery table before adapting analytics queries.
SELECT
  table_name,
  column_name,
  data_type,
  is_nullable
FROM `project.dataset.INFORMATION_SCHEMA.COLUMNS`
WHERE table_name = "weathernext_2_0_0"
ORDER BY ordinal_position;
