// WeatherNext 2 Earth Engine example.
// Requires access to the WeatherNext 2 Earth Engine dataset.
var dataset = ee.ImageCollection('projects/gcp-public-data-weathernext/assets/weathernext_2_0_0')
  .filter(ee.Filter.date('2025-10-09T00:00:00Z', '2025-10-09T00:01:00Z'))
  .filter(ee.Filter.eq('ensemble_member', '8'))
  .filter(ee.Filter.eq('forecast_hour', 24));

var image = dataset.select('2m_temperature').first();
Map.setCenter(-70.66, -33.45, 4);
Map.addLayer(image, {
  min: 220,
  max: 320,
  palette: ['darkblue', 'blue', 'cyan', 'green', 'yellow', 'orange', 'red', 'darkred']
}, '2m temperature');
