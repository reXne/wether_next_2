import unittest

from weathernext2_starter.queries import (
    build_bigquery_schema_sql,
    build_bigquery_sql,
    build_earth_engine_snippet,
)


class QueryBuilderTests(unittest.TestCase):
    def test_bigquery_sql_contains_valid_filters(self):
        sql = build_bigquery_sql(
            table="project.dataset.weathernext_2_0_0",
            variable="2m_temperature",
            start_time="2025-10-09T00:00:00Z",
            forecast_hour=24,
            ensemble_member=8,
        )
        self.assertIn("`project.dataset.weathernext_2_0_0`", sql)
        self.assertIn("`2m_temperature` AS value", sql)
        self.assertIn('TIMESTAMP("2025-10-09T00:00:00Z")', sql)
        self.assertIn("CAST(forecast_hour AS INT64) = 24", sql)

    def test_earth_engine_snippet_uses_official_collection(self):
        snippet = build_earth_engine_snippet(
            variable="2m_temperature",
            start_time="2025-10-09T00:00:00Z",
            forecast_hour=24,
            ensemble_member=8,
        )
        self.assertIn("projects/gcp-public-data-weathernext/assets/weathernext_2_0_0", snippet)
        self.assertIn(".filter(ee.Filter.eq('ensemble_member', '8'))", snippet)
        self.assertIn("dataset.select('2m_temperature')", snippet)

    def test_bigquery_schema_sql_uses_information_schema(self):
        sql = build_bigquery_schema_sql(project="project", dataset="dataset")
        self.assertIn("INFORMATION_SCHEMA.COLUMNS", sql)
        self.assertIn('WHERE table_name = "weathernext_2_0_0"', sql)


if __name__ == "__main__":
    unittest.main()
