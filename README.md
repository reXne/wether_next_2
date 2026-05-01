# WeatherNext 2 Starter

Este repositorio es una implementacion practica para trabajar con WeatherNext 2 desde
Python. No reimplementa ni extrae el modelo propietario de Google DeepMind: WeatherNext 2 se
ofrece oficialmente como datos en BigQuery, Earth Engine y Google Cloud Storage, y como inferencia
gestionada en Vertex AI bajo acceso permitido. Este proyecto arma la capa de uso alrededor de esas
interfaces y agrega una demo local simplificada para entender la idea de ensambles con ruido
funcional.

## Que incluye

- CLI `weathernext2` para generar snippets de BigQuery, Earth Engine, GCS/Zarr y Vertex AI.
- Especificacion local de variables, resolucion, horizonte y calendario de publicacion.
- Demo local `toy-fgn` que genera ensambles probabilisticos pequenos sin credenciales.
- Metrica CRPS para evaluar ensambles contra una observacion.
- Guia explicativa en LaTeX: [`docs/guide.tex`](docs/guide.tex).
- Tests unitarios para validar queries, snippets y la demo local.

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
make demo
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

La demo local no es WeatherNext 2 real. Sirve para explicar el patron probabilistico: desde un
estado inicial sintetico se generan multiples trayectorias coherentes usando ruido de baja
dimension. Para producir forecasts reales necesitas acceso al dataset/modelo oficial y credenciales
de Google Cloud.
