# Solar CNN1D Forecast

Pronóstico horitario de potencia `AC_POWER` de una planta fotovoltaica usando una CNN temporal 1D dilatada.

## Resumen técnico

- Entrada: 24 pasos de 15 minutos (6 horas), 8 variables.
- Salida: 4 pasos de 15 minutos (1 hora).
- 22 inversores representados por `nn.Embedding(22, 8)`.
- Arquitectura principal: tres bloques convolucionales residuales con dilataciones `1, 2, 4`.
- Comparación: Persistencia, Media Horaria y `SolarBiGRU`.
- Tuning: Optuna sobre filtros, learning rate, dropout y weight decay.
- Reproducibilidad: semillas 42, 123 y 999.

## Resultados actuales
Tabla test real (`2020-06-13` a `2020-06-17`):

| Modelo | MAE | RMSE | MAE diurno |
|---|---:|---:|---:|
| Persistencia | 288.728 kW | 474.286 kW | — |
| Media horaria | 79.225 kW | 148.404 kW | — |
| SolarBiGRU | 67.455 kW | 125.082 kW | 125.357 kW |
| SolarCNN1D | 88.595 kW | 145.888 kW | 148.006 kW |

CNN multisemilla: MAE test `86.335 ± 1.676 kW`; mejor semilla 999.
Optuna seleccionó 48 filtros, LR `0.002932`, dropout `0.223026` y weight decay `1.9789e-05`.

## Ejecución desde cero

Requisitos: Windows, Python 3.13 y `uv`.

```powershell
git clone <URL_DEL_REPOSITORIO>
cd solar-cnn1d-forecast
uv sync
uv run python -m src.pipeline
uv run streamlit run app/streamlit_app.py
```

El pipeline copia automáticamente los CSV originales desde `C:\Users\coco\Downloads`, prepara datos,
entrena, registra experimentos, evalúa, ejecuta XAI y genera los artefactos.

## Validación

```powershell
uv run ruff check . --fix
uv run pytest
```

## Artefactos principales

| Artefacto | Uso |
|---|---|
| `artifacts/audit.json` | Auditoría M1 |
| `artifacts/best_model.pt` | Mejor modelo CNN |
| `artifacts/metrics_summary.json` | Métricas reales |
| `artifacts/m1_preprocessing_before_after.png` | Preprocesado M1 |
| `artifacts/m2_learning_curves.png` | Curvas por época y semilla |
| `artifacts/m3_error_cases.png` | Tres peores casos |
| `artifacts/m3_integrated_gradients.png` | XAI IG |
| `runs.csv` | Registro de ejecuciones |

## Prueba de no regresión

La suite exige que la CNN mejore al menos 25 % el MAE de persistencia en test.