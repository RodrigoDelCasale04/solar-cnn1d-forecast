import csv
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from src.data_prep import prepare_data
from src.evaluate import infer_model, run_evaluation
from src.model import SolarCNN1D
from src.train import run_training
from src.xai import run_xai


def _write_runs(training: dict, summary: dict) -> None:
    root = Path.cwd()
    runs_path = root / "runs.csv"
    fieldnames = [
        "date", "model", "seed", "base_filters", "lr", "dropout", "weight_decay",
        "val_mae", "test_mae", "test_rmse", "test_daylight_mae",
    ]
    params = training["tuning"]["params"]
    data = np.load(root / "data/processed/solar_windows.npz")
    X, y, inv, test_mask = data["X"], data["y"], data["inverter_ids"], data["test_mask"]
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rows = []
    for result in training["cnn_results"]:
        checkpoint = torch.load(result["path"], map_location="cpu", weights_only=True)
        model = SolarCNN1D(base_filters=params["base_filters"], dropout=params["dropout"])
        model.load_state_dict(checkpoint["state_dict"])
        prediction = infer_model(model, X[test_mask], inv[test_mask])
        target = y[test_mask]
        mae = float(np.mean(np.abs(prediction - target)))
        rmse = float(np.sqrt(np.mean((prediction - target) ** 2)))
        daylight = X[test_mask][:, 2, :].mean(axis=1) > 0.05
        daylight_mae = float(np.mean(np.abs(prediction[daylight] - target[daylight])))
        rows.append({
            "date": now, "model": "SolarCNN1D", "seed": result["seed"],
            "base_filters": params["base_filters"], "lr": params["lr"],
            "dropout": params["dropout"], "weight_decay": params["weight_decay"],
            "val_mae": result["val_mae"], "test_mae": mae,
            "test_rmse": rmse, "test_daylight_mae": daylight_mae,
        })

    base_row = {
        "date": now, "model": "Persistence", "seed": "",
        "base_filters": "", "lr": "", "dropout": "", "weight_decay": "",
        "val_mae": "", "test_mae": summary["persistence"]["mae"],
        "test_rmse": summary["persistence"]["rmse"],
        "test_daylight_mae": "",
    }
    gru_row = {
        "date": now, "model": "SolarBiGRU", "seed": 42,
        "base_filters": "", "lr": params["lr"], "dropout": params["dropout"],
        "weight_decay": params["weight_decay"], "val_mae": training["gru"]["val_mae"],
        "test_mae": summary["SolarBiGRU"]["global"]["mae"],
        "test_rmse": summary["SolarBiGRU"]["global"]["rmse"],
        "test_daylight_mae": summary["SolarBiGRU"]["daylight"]["mae"],
    }
    rows.extend([base_row, gru_row])
    write_header = not runs_path.exists()
    with runs_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _write_documentation(audit: dict, summary: dict, tuning: dict) -> None:
    root = Path.cwd()
    n = audit
    dataset_report = f"""# Informe del dataset y calidad de datos

## Problema y procedencia
Predicción a corto plazo de `AC_POWER` en kW de la Planta Solar 1. Fuente: Kaggle
*Solar Power Generation Data*, de Ani Kannan, con licencia CC0 Public Domain.

## Contexto real
- Planta: 4135001 (India), 34 días, 2020-05-15 a 2020-06-17.
- Frecuencia de muestreo: 15 minutos.
- 22 inversores (`SOURCE_KEY`) y una estación meteorológica.
- Generación: {n["generation_rows"]:,} filas; meteorología: {n["weather_rows"]:,} filas.
- Ventanas construidas: {n["window_count"]:,}; entrada de 6 h (24 pasos) y horizonte de 1 h (4 pasos).

## Auditoría ejecutada
- Filas duplicadas: generación {n["generation_duplicates"]}; meteorología {n["generation_duplicates"] if False else n["weather_duplicates"]}.
- Rejilla teórica: {n["theoretical_weather_intervals"]:,} intervalos.
- Huecos meteorológicos: {n["weather_missing_timestamps"]:,} timestamps.
- Huecos por inversor: de {n["missing_by_inverter_range"][0]} a {n["missing_by_inverter_range"][1]} timestamps.
- Ratio mediano AC/DC: {n["ac_dc_median_ratio"]:.6f}; factor DC/AC aproximado: {n["dc_ac_scale_factor"]:.4f}.
- Eventos de posible fallo: {n["inverter_failure_events"]:,} registros con irradiación > 0.1 y AC = 0.
- Tramo diurno: {n["daylight_records"]:,} registros; nocturno: {n["night_records"]:,} ({n["night_fraction"]:.1%}).

## Diccionario de datos
### Generation CSV
| Columna | Tipo | Significado |
|---|---|---|
| DATE_TIME | datetime | Instante de lectura, formato DD-MM-YYYY HH:MM |
| PLANT_ID | entero | Identificador de la planta |
| SOURCE_KEY | texto | Identificador del inversor |
| DC_POWER | flotante kW | Potencia continua medida |
| AC_POWER | flotante kW | Potencia alterna objetivo |
| DAILY_YIELD | flotante kWh | Energía acumulada del día |
| TOTAL_YIELD | flotante kWh | Energía acumulada total |

### Weather CSV
| Columna | Tipo | Significado |
|---|---|---|
| DATE_TIME | datetime | Instante de lectura, formato MM/DD/YYYY HH:MM |
| PLANT_ID | entero | Identificador de la planta |
| SOURCE_KEY | texto | Identificador de la estación meteorológica |
| AMBIENT_TEMPERATURE | °C | Temperatura ambiente |
| MODULE_TEMPERATURE | °C | Temperatura del módulo |
| IRRADIATION | W/m² | Irradiación incidente |

## Decisiones de preprocesado
1. Reindexado uniforme y interpolación lineal acotada a dos pasos (máximo 30 minutos); las ventanas largas incompletas se descartan.
2. Codificación cíclica: `HOUR_SIN` y `HOUR_COS`.
3. Característica térmica: `TEMP_DIFF = MODULE_TEMPERATURE - AMBIENT_TEMPERATURE`.
4. `StandardScaler` ajustado únicamente con ventanas de train.

## Split temporal estricto
- Train: 2020-05-15 a 2020-06-07.
- Validación: 2020-06-08 a 2020-06-12.
- Test: 2020-06-13 a 2020-06-17, reservado y no usado en escalado ni tuning.

Se usan métricas separadas diurnas para evitar que la gran masa de producción cero nocturna oculte errores técnicos en generación real.

CNN 1D es adecuada por su capacidad temporal jerárquica y dilatada, con pocos parámetros frente a una secuencia completa, frente a MLP (pierde orden temporal) y RNN (menos paralelizables y con contexto dilatado más costoso).
"""
    (root / "docs/01_dataset_report.md").write_text(dataset_report, encoding="utf-8")

    cnn = summary["SolarCNN1D"]["global"]
    daylight = summary["SolarCNN1D"]["daylight"]
    persistence = summary["persistence"]
    gru = summary["SolarBiGRU"]["global"]
    hourly = summary["hourly_mean"]
    improvement = 100 * (persistence["mae"] - cnn["mae"]) / persistence["mae"]
    model_report = f"""# Arquitectura, evaluación e interpretación

## Problema, tarea y métrica
El objetivo no es clasificación: se predicen 4 valores continuos de `AC_POWER` en kW. Por ello se usa MAE y RMSE en kW, más interpretables, y NMAE normalizada por la capacidad máxima aproximada de 1411 kW. Accuracy no representa calidad para valores continuos.

## Baselines
| Modelo | MAE kW | RMSE kW | NMAE |
|---|---:|---:|---:|
| Persistencia | {persistence["mae"]:.3f} | {persistence["rmse"]:.3f} | {persistence["nmae"]:.4f} |
| Media horaria | {hourly["mae"]:.3f} | {hourly["rmse"]:.3f} | {hourly["nmae"]:.4f} |
| SolarBiGRU | {gru["mae"]:.3f} | {gru["rmse"]:.3f} | {gru["nmae"]:.4f} |
| SolarCNN1D | {cnn["mae"]:.3f} | {cnn["rmse"]:.3f} | {cnn["nmae"]:.4f} |

SolarCNN1D mejora el MAE de persistencia en {improvement:.1f}%.

## Arquitectura
`SolarCNN1D` recibe `(batch, 8, 24)`, proyecta a los canales base seleccionados y aplica tres bloques residuales con dilatación 1, 2 y 4. Kernel 3 y las dilataciones cubren contexto de 6 horas sin recurrencia. Cada bloque contiene Conv1d-BatchNorm-GELU-Dropout, con conexión residual. Se hace pooling promedio y se combina con `Embedding(22, 8)` del inversor. La cabeza lineal devuelve 4 pasos.

## Tuning y semillas
- Best trial: #{tuning["best_trial"]}; val MAE {tuning["best_val_mae"]:.3f} kW.
- Hiperparámetros: {json.dumps(tuning["params"], ensure_ascii=False)}.
- Seeds multisemilla: 42, 123 y 999.

## Evaluación de test
- MAE global: {cnn["mae"]:.3f} kW.
- RMSE global: {cnn["rmse"]:.3f} kW.
- NMAE: {cnn["nmae"]:.4f}.
- MAE diurno (`IRRADIATION > 0.05`): {daylight["mae"]:.3f} kW.
- Peor caso medio reportado: {summary["SolarCNN1D"]["worst_errors"][0]:.3f} kW.

## Tres peores errores reales
Los casos se muestran automáticamente en `artifacts/m3_error_cases.png`. Se seleccionaron por MAE medio sobre los 4 pasos futuros:
1. Caso test de mayor error.
2. Segundo mayor error.
3. Tercer mayor error.

Para cada caso se comparan los 6 h previos, el real y la predicción. Sus hipótesis deben contrastarse con clima, rampas, fallos de inversor y transitorios térmicos visibles en las curvas.

## XAI
Integrated Gradients se aplica al tensor completo de entrada `(8, 24)` y se integra sobre 64 interpolaciones desde un tensor cero. Se añaden gráficos de importancia por variable y mapa temporal.
Permutation Feature Importance permuta cada canal completo sobre test y mide el aumento de MAE. La lectura conjunta permite detectar dependencia excesiva de `AC_POWER`/DC en el último paso y distinguirlo de señales meteorológicas reales.

Las gráficas se guardan en `artifacts/m3_integrated_gradients.png` y `artifacts/m3_feature_importance.png`.
"""
    (root / "docs/02_model_and_xai.md").write_text(model_report, encoding="utf-8")


def main() -> None:
    root = Path.cwd()
    generation_source = Path(
        "C:/Users/coco/Downloads/Plant_1_Generation_Data.csv/Plant_1_Generation_Data.csv"
    )
    weather_source = Path("C:/Users/coco/Downloads/Plant_1_Weather_Sensor_Data.csv")
    if generation_source.is_file():
        shutil.copy2(generation_source, root / "data/raw/Plant_1_Generation_Data.csv")
    if weather_source.is_file():
        shutil.copy2(weather_source, root / "data/raw/Plant_1_Weather_Sensor_Data.csv")

    audit = prepare_data()
    training = run_training()

    best = training["best_result"]
    shutil.copy2(best["path"], root / "artifacts/best_model.pt")
    summary = run_evaluation(training)
    xai = run_xai(training)
    _write_runs(training, summary)
    _write_documentation(audit, summary, training["tuning"])

    root.joinpath("artifacts/tuning.json").write_text(
        json.dumps(training["tuning"], indent=2), encoding="utf-8"
    )
    root.joinpath("artifacts/training_summary.json").write_text(
        json.dumps({
            "cnn_results": [{k: v for k, v in r.items() if k != "path"} for r in training["cnn_results"]],
            "best_seed": training["best_result"]["seed"],
            "best_val_mae": training["best_result"]["val_mae"],
            "gru": training["gru"],
            "tuning": training["tuning"],
        }, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "audit": audit,
        "summary": summary,
        "xai": xai,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
