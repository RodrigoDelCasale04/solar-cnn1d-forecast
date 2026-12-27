# Arquitectura, evaluación e interpretación

## Problema, tarea y métrica
El objetivo no es clasificación: se predicen 4 valores continuos de `AC_POWER` en kW. Por ello se usa MAE y RMSE en kW, más interpretables, y NMAE normalizada por la capacidad máxima aproximada de 1411 kW. Accuracy no representa calidad para valores continuos.

## Baselines
| Modelo | MAE kW | RMSE kW | NMAE |
|---|---:|---:|---:|
| Persistencia | 288.728 | 474.286 | 0.2046 |
| Media horaria | 79.225 | 148.404 | 0.0561 |
| SolarBiGRU | 67.455 | 125.082 | 0.0478 |
| SolarCNN1D | 88.595 | 145.888 | 0.0628 |

SolarCNN1D mejora el MAE de persistencia en 69.3%.

## Arquitectura
`SolarCNN1D` recibe `(batch, 8, 24)`, proyecta a los canales base seleccionados y aplica tres bloques residuales con dilatación 1, 2 y 4. Kernel 3 y las dilataciones cubren contexto de 6 horas sin recurrencia. Cada bloque contiene Conv1d-BatchNorm-GELU-Dropout, con conexión residual. Se hace pooling promedio y se combina con `Embedding(22, 8)` del inversor. La cabeza lineal devuelve 4 pasos.

## Tuning y semillas
- Best trial: #1; val MAE 102.338 kW.
- Hiperparámetros: {"base_filters": 48, "lr": 0.0029321046727278604, "dropout": 0.22302638254006207, "weight_decay": 1.9789105754912622e-05}.
- Seeds multisemilla: 42, 123 y 999.
- MAE test por seed: 84.641 kW, 85.768 kW y 88.595 kW; media ± desviación estándar = `86.335 ± 1.676 kW`.

## Evaluación de test
- MAE global: 88.595 kW.
- RMSE global: 145.888 kW.
- NMAE: 0.0628.
- MAE diurno (`IRRADIATION > 0.05`): 148.006 kW.
- Peor caso medio reportado: 889.403 kW.

## Tres peores errores reales
Los casos se muestran automáticamente en `artifacts/m3_error_cases.png`. Se seleccionaron por MAE medio sobre los 4 pasos futuros:
1. 2020-06-14 11:30, inversor `bvBOhCH3iADSZry`: real `[0, 0, 0, 0] kW`, predicción `[888.95, 894.89, 886.59, 887.17] kW`, MAE `889.40 kW`. Hipótesis: fallo técnico o desconexión diurna, no explicado por la ventana meteorológica resumida.
2. 2020-06-14 11:30, inversor `1BY6WEcLGh8j5v7`: real `[0, 0, 0, 0] kW`, predicción `[889.15, 894.70, 886.22, 886.76] kW`, MAE `889.21 kW`. Hipótesis: caída simultánea de producción con posible evento de planta/curtailment o fallo compartido.
3. 2020-06-14 12:30, inversor `bvBOhCH3iADSZry`: real `[0, 0, 0, 0] kW`, predicción `[774.91, 779.57, 771.57, 771.56] kW`, MAE `774.40 kW`. Hipótesis: persistencia de desconexión observada una hora antes; conviene usar señales binarias de disponibilidad y alarmas.

## XAI
Integrated Gradients se aplica al tensor completo de entrada `(8, 24)` y se integra sobre 64 interpolaciones desde un tensor cero. Se añaden gráficos de importancia por variable y mapa temporal.
Permutation Feature Importance permuta cada canal completo sobre test y mide el aumento de MAE. La lectura conjunta permite detectar dependencia excesiva de `AC_POWER`/DC en el último paso y distinguirlo de señales meteorológicas reales.

Resultados reales: Irradiación fue la principal señal física de IG (`28.68`) y el par cíclico
hora llegó a dominar PFI (`126.27` para HOUR_SIN y `56.18` para HOUR_COS). DC_POWER tuvo
IG `21.12` y PFI `11.55 kW`. Esto confirma que el modelo aprendió relaciones físicas, pero
también existe riesgo de cues espurias horarios y dependencia de la potencia previa.

Las gráficas se guardan en `artifacts/m3_integrated_gradients.png` y `artifacts/m3_feature_importance.png`.
