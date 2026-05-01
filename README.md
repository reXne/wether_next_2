# WeatherNext 2 Reproducible Starter

Este repositorio apunta a una version reproducible y entendible inspirada en WeatherNext 2.
No contiene pesos propietarios ni pretende igualar el sistema de Google DeepMind, pero si intenta
implementar localmente las ideas centrales en una escala pequena:

- estado meteorologico en grilla lat/lon,
- dinamica autoregresiva de mediano plazo,
- aprendizaje de marginals con una regresion entrenable,
- ensambles probabilisticos,
- ruido de baja dimension en espacio funcional para escenarios espacialmente coherentes.

Tambien deja conectores/snippets hacia las superficies oficiales de Google Cloud para comparar o
usar datos reales cuando tengas acceso.

## Que incluye

- `MiniWeatherNext2`: replica educativa entrenable en NumPy.
- Generador sintetico reproducible de trayectorias meteorologicas.
- CLI para entrenar y ejecutar forecasts locales de ensamble.
- CLI `weathernext2` para generar snippets de BigQuery, Earth Engine, GCS/Zarr y Vertex AI.
- Especificacion local de variables, resolucion, horizonte y calendario de publicacion.
- Demo local `toy-fgn` mas simple, mantenida como introduccion.
- Metrica CRPS para evaluar ensambles contra una observacion.
- Guia explicativa en LaTeX: [`docs/guide.tex`](docs/guide.tex).
- Tests unitarios para validar el modelo educativo, queries, snippets y demos locales.

## Instalacion local

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Para usar conectores reales instala extras segun el backend:

```bash
python -m pip install -e ".[bigquery]"
python -m pip install -e ".[gcs]"
python -m pip install -e ".[earthengine]"
```

## Uso rapido

Tambien puedes usar los targets del `Makefile`:

```bash
make test
make mini-demo
```

Entrenar una replica educativa local:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli train-mini \
  --model-path artifacts/mini_weathernext2.npz \
  --sequences 24 \
  --steps 10
```

Ejecutar un forecast de ensamble con ese modelo:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli forecast-mini \
  --model-path artifacts/mini_weathernext2.npz \
  --lat -33.45 \
  --lon -70.66 \
  --horizon-hours 72 \
  --members 16 \
  --summary \
  --output examples/mini_forecast_summary.csv
```

Entrenar y pronosticar en un solo comando:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli mini-demo \
  --summary \
  --output examples/mini_forecast_summary.csv
```

Mostrar metadatos del modelo:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli metadata
```

Generar un snippet de Earth Engine:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli earthengine-snippet \
  --start-time 2025-10-09T00:00:00Z \
  --forecast-hour 24 \
  --ensemble-member 8 \
  --variable 2m_temperature
```

Generar SQL para BigQuery:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli bigquery-sql \
  --table mi-proyecto.mi_dataset.weathernext_2_0_0 \
  --start-time 2025-10-09T00:00:00Z \
  --forecast-hour 24 \
  --ensemble-member 8 \
  --variable 2m_temperature
```

Inspeccionar primero el esquema de la tabla suscrita:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli bigquery-schema-sql \
  --project mi-proyecto \
  --dataset mi_dataset
```

Ejecutar la demo local:

```bash
PYTHONPATH=src python3 -m weathernext2_starter.cli toy-fgn \
  --lat -33.45 \
  --lon -70.66 \
  --forecast-hour 24 \
  --members 16 \
  --output examples/toy_forecast.csv
```

## Fuentes oficiales usadas

- WeatherNext 2 overview: https://deepmind.google/science/weathernext/
- WeatherNext developer docs: https://developers.google.com/weathernext
- BigQuery guide: https://developers.google.com/weathernext/guides/bigquery
- Earth Engine catalog: https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_weathernext_2_0_0
- Vertex AI access notes: https://developers.google.com/weathernext/guides/access-vmg

## Limite de esta implementacion

`MiniWeatherNext2` no es WeatherNext 2 real. Es una replica educativa: reemplaza la FGN/GNN/Graph
Transformer de produccion por una regresion ridge interpretable y datos sinteticos. Sirve para
leer, entrenar, modificar y entender el flujo completo sin credenciales ni hardware especializado.
Para forecasts reales necesitas acceso al dataset/modelo oficial y credenciales de Google Cloud.
