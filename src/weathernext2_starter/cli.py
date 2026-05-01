"""Command line interface for the WeatherNext 2 starter kit."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .mini_weathernext import (
    MINI_VARIABLES,
    MiniWeatherNext2,
    MiniWeatherNextConfig,
    TrainingConfig,
    create_grid,
    extract_point_forecast,
    initial_state,
    summarize_rows,
    train_reproducible_mini_model,
)
from .queries import (
    build_bigquery_schema_sql,
    build_bigquery_sql,
    build_earth_engine_snippet,
    build_gcs_xarray_snippet,
    build_vertex_config,
    model_metadata_json,
)
from .toy_fgn import TOY_VARIABLES, ToyFGNConfig, point_ensemble, summarize_point


def _write_text(text: str, output: str | None) -> None:
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        print(text)


def _cmd_metadata(args: argparse.Namespace) -> int:
    _write_text(model_metadata_json(), args.output)
    return 0


def _cmd_bigquery_sql(args: argparse.Namespace) -> int:
    sql = build_bigquery_sql(
        table=args.table,
        variable=args.variable,
        start_time=args.start_time,
        forecast_hour=args.forecast_hour,
        ensemble_member=args.ensemble_member,
        limit=args.limit,
    )
    _write_text(sql, args.output)
    return 0


def _cmd_bigquery_schema_sql(args: argparse.Namespace) -> int:
    sql = build_bigquery_schema_sql(
        project=args.project,
        dataset=args.dataset,
        table_name=args.table_name,
    )
    _write_text(sql, args.output)
    return 0


def _cmd_earthengine_snippet(args: argparse.Namespace) -> int:
    snippet = build_earth_engine_snippet(
        variable=args.variable,
        start_time=args.start_time,
        forecast_hour=args.forecast_hour,
        ensemble_member=args.ensemble_member,
        min_value=args.min,
        max_value=args.max,
    )
    _write_text(snippet, args.output)
    return 0


def _cmd_gcs_snippet(args: argparse.Namespace) -> int:
    _write_text(build_gcs_xarray_snippet(), args.output)
    return 0


def _cmd_vertex_config(args: argparse.Namespace) -> int:
    config = build_vertex_config(
        forecast_init_time=args.forecast_init_time,
        output_gcs_uri=args.output_gcs_uri,
        horizon_hours=args.horizon_hours,
        num_samples=args.num_samples,
        enable_hourly_prediction=args.enable_hourly_prediction,
    )
    _write_text(config, args.output)
    return 0


def _cmd_toy_fgn(args: argparse.Namespace) -> int:
    config = ToyFGNConfig(
        members=args.members,
        forecast_hour=args.forecast_hour,
        seed=args.seed,
    )
    rows = point_ensemble(
        latitude=args.lat,
        longitude=args.lon,
        variable=args.variable,
        config=config,
    )
    fieldnames = ["ensemble_member", "forecast_hour", "latitude", "longitude", "variable", "value"]

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_point(rows)
    print(
        "summary: "
        + ", ".join(f"{name}={value:.3f}" for name, value in summary.items()),
        file=sys.stderr,
    )
    return 0


def _cmd_train_mini(args: argparse.Namespace) -> int:
    model_config = MiniWeatherNextConfig(
        lat_points=args.lat_points,
        lon_points=args.lon_points,
        step_hours=args.step_hours,
        ridge=args.ridge,
        seed=args.seed,
    )
    training_config = TrainingConfig(
        sequences=args.sequences,
        steps=args.steps,
        process_noise=args.process_noise,
        seed=args.training_seed,
    )
    model, _lats, _lons = train_reproducible_mini_model(
        model_config=model_config,
        training_config=training_config,
    )
    output_path = Path(args.model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    residuals = ", ".join(
        f"{variable}={std:.6g}"
        for variable, std in zip(MINI_VARIABLES, model.residual_std)
    )
    print(f"saved mini model: {output_path}")
    print(f"residual_std: {residuals}")
    return 0


def _write_csv(rows: list[dict[str, float | int | str]], output: str | None) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        handle = output_path.open("w", encoding="utf-8", newline="")
        close = True
    else:
        handle = sys.stdout
        close = False
    try:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if close:
            handle.close()


def _cmd_forecast_mini(args: argparse.Namespace) -> int:
    model = MiniWeatherNext2.load(args.model_path)
    lats, lons = create_grid(model.config)
    init = initial_state(
        lats,
        lons,
        seed=args.init_seed,
        perturbation_scale=args.init_perturbation,
    )
    ensemble = model.rollout(
        init,
        lats,
        lons,
        horizon_hours=args.horizon_hours,
        members=args.members,
        seed=args.seed,
        stochastic=not args.deterministic,
    )
    rows = extract_point_forecast(
        ensemble,
        lats,
        lons,
        latitude=args.lat,
        longitude=args.lon,
        step_hours=model.config.step_hours,
    )
    if args.summary:
        rows = summarize_rows(rows)
    _write_csv(rows, args.output)
    if args.output:
        print(f"saved forecast: {args.output}")
    return 0


def _cmd_mini_demo(args: argparse.Namespace) -> int:
    model_config = MiniWeatherNextConfig(
        lat_points=args.lat_points,
        lon_points=args.lon_points,
        step_hours=6,
        ridge=1e-3,
        seed=args.seed,
    )
    training_config = TrainingConfig(
        sequences=args.sequences,
        steps=args.steps,
        process_noise=0.03,
        seed=args.seed + 1,
    )
    model, lats, lons = train_reproducible_mini_model(
        model_config=model_config,
        training_config=training_config,
    )
    init = initial_state(lats, lons, seed=args.seed + 2)
    ensemble = model.rollout(
        init,
        lats,
        lons,
        horizon_hours=args.horizon_hours,
        members=args.members,
        seed=args.seed + 3,
    )
    rows = extract_point_forecast(
        ensemble,
        lats,
        lons,
        latitude=args.lat,
        longitude=args.lon,
        step_hours=model.config.step_hours,
    )
    rows = summarize_rows(rows) if args.summary else rows
    _write_csv(rows, args.output)
    if args.output:
        print(f"saved mini demo forecast: {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weathernext2",
        description="Starter CLI para WeatherNext 2 y una demo local FGN simplificada.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    metadata = subparsers.add_parser("metadata", help="Imprime metadatos oficiales del modelo.")
    metadata.add_argument("--output", help="Archivo de salida opcional.")
    metadata.set_defaults(func=_cmd_metadata)

    bq = subparsers.add_parser("bigquery-sql", help="Genera SQL para BigQuery.")
    bq.add_argument("--table", required=True, help="Tabla fully-qualified: project.dataset.table")
    bq.add_argument("--start-time", required=True, help="Init time ISO-8601, por ejemplo 2025-10-09T00:00:00Z")
    bq.add_argument("--forecast-hour", type=int, required=True, help="Lead time en horas, multiplo de 6.")
    bq.add_argument("--ensemble-member", type=int, required=True, help="Miembro del ensamble 0..63.")
    bq.add_argument("--variable", required=True, help="Variable WeatherNext 2, por ejemplo 2m_temperature.")
    bq.add_argument("--limit", type=int, default=100, help="Limite de filas.")
    bq.add_argument("--output", help="Archivo de salida opcional.")
    bq.set_defaults(func=_cmd_bigquery_sql)

    bq_schema = subparsers.add_parser(
        "bigquery-schema-sql",
        help="Genera SQL para inspeccionar el esquema de la tabla suscrita.",
    )
    bq_schema.add_argument("--project", required=True)
    bq_schema.add_argument("--dataset", required=True)
    bq_schema.add_argument("--table-name", default="weathernext_2_0_0")
    bq_schema.add_argument("--output", help="Archivo de salida opcional.")
    bq_schema.set_defaults(func=_cmd_bigquery_schema_sql)

    ee = subparsers.add_parser("earthengine-snippet", help="Genera snippet JavaScript para Earth Engine.")
    ee.add_argument("--start-time", required=True)
    ee.add_argument("--forecast-hour", type=int, required=True)
    ee.add_argument("--ensemble-member", type=int, required=True)
    ee.add_argument("--variable", required=True)
    ee.add_argument("--min", type=float, help="Minimo para visualizacion.")
    ee.add_argument("--max", type=float, help="Maximo para visualizacion.")
    ee.add_argument("--output", help="Archivo de salida opcional.")
    ee.set_defaults(func=_cmd_earthengine_snippet)

    gcs = subparsers.add_parser("gcs-snippet", help="Genera snippet Python para abrir Zarr en GCS.")
    gcs.add_argument("--output", help="Archivo de salida opcional.")
    gcs.set_defaults(func=_cmd_gcs_snippet)

    vertex = subparsers.add_parser("vertex-config", help="Genera JSON de configuracion para Vertex AI EAP.")
    vertex.add_argument("--forecast-init-time", required=True)
    vertex.add_argument("--output-gcs-uri", required=True)
    vertex.add_argument("--horizon-hours", type=int, default=240)
    vertex.add_argument("--num-samples", type=int, default=64)
    vertex.add_argument("--enable-hourly-prediction", action="store_true")
    vertex.add_argument("--output", help="Archivo de salida opcional.")
    vertex.set_defaults(func=_cmd_vertex_config)

    toy = subparsers.add_parser("toy-fgn", help="Genera ensamble local sintetico.")
    toy.add_argument("--lat", type=float, required=True)
    toy.add_argument("--lon", type=float, required=True)
    toy.add_argument("--forecast-hour", type=int, default=24)
    toy.add_argument("--members", type=int, default=16)
    toy.add_argument("--seed", type=int, default=7)
    toy.add_argument("--variable", choices=TOY_VARIABLES, default="2m_temperature")
    toy.add_argument("--output", help="CSV de salida opcional.")
    toy.set_defaults(func=_cmd_toy_fgn)

    train_mini = subparsers.add_parser(
        "train-mini",
        help="Entrena una replica educativa MiniWeatherNext2 con datos sinteticos.",
    )
    train_mini.add_argument("--model-path", default="artifacts/mini_weathernext2.npz")
    train_mini.add_argument("--lat-points", type=int, default=18)
    train_mini.add_argument("--lon-points", type=int, default=36)
    train_mini.add_argument("--step-hours", type=int, default=6)
    train_mini.add_argument("--sequences", type=int, default=24)
    train_mini.add_argument("--steps", type=int, default=10)
    train_mini.add_argument("--ridge", type=float, default=1e-3)
    train_mini.add_argument("--process-noise", type=float, default=0.03)
    train_mini.add_argument("--seed", type=int, default=42)
    train_mini.add_argument("--training-seed", type=int, default=123)
    train_mini.set_defaults(func=_cmd_train_mini)

    forecast_mini = subparsers.add_parser(
        "forecast-mini",
        help="Genera un forecast de ensamble con un modelo MiniWeatherNext2 entrenado.",
    )
    forecast_mini.add_argument("--model-path", default="artifacts/mini_weathernext2.npz")
    forecast_mini.add_argument("--lat", type=float, required=True)
    forecast_mini.add_argument("--lon", type=float, required=True)
    forecast_mini.add_argument("--horizon-hours", type=int, default=72)
    forecast_mini.add_argument("--members", type=int, default=16)
    forecast_mini.add_argument("--seed", type=int, default=202)
    forecast_mini.add_argument("--init-seed", type=int, default=303)
    forecast_mini.add_argument("--init-perturbation", type=float, default=1.0)
    forecast_mini.add_argument("--deterministic", action="store_true")
    forecast_mini.add_argument("--summary", action="store_true")
    forecast_mini.add_argument("--output", help="CSV de salida opcional.")
    forecast_mini.set_defaults(func=_cmd_forecast_mini)

    mini_demo = subparsers.add_parser(
        "mini-demo",
        help="Entrena y ejecuta la replica educativa en un solo comando.",
    )
    mini_demo.add_argument("--lat", type=float, default=-33.45)
    mini_demo.add_argument("--lon", type=float, default=-70.66)
    mini_demo.add_argument("--lat-points", type=int, default=14)
    mini_demo.add_argument("--lon-points", type=int, default=28)
    mini_demo.add_argument("--sequences", type=int, default=12)
    mini_demo.add_argument("--steps", type=int, default=8)
    mini_demo.add_argument("--horizon-hours", type=int, default=48)
    mini_demo.add_argument("--members", type=int, default=8)
    mini_demo.add_argument("--seed", type=int, default=77)
    mini_demo.add_argument("--summary", action="store_true")
    mini_demo.add_argument("--output", help="CSV de salida opcional.")
    mini_demo.set_defaults(func=_cmd_mini_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
