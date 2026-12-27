# Informe del dataset y calidad de datos

## Problema y procedencia
Predicción a corto plazo de `AC_POWER` en kW de la Planta Solar 1. Fuente: Kaggle
*Solar Power Generation Data*, de Ani Kannan, con licencia CC0 Public Domain.

## Contexto real
- Planta: 4135001 (India), 34 días, 2020-05-15 a 2020-06-17.
- Frecuencia de muestreo: 15 minutos.
- 22 inversores (`SOURCE_KEY`) y una estación meteorológica.
- Generación: 68,778 filas; meteorología: 3,182 filas.
- Ventanas construidas: 17,325; entrada de 6 h (24 pasos) y horizonte de 1 h (4 pasos).

## Auditoría ejecutada
- Filas duplicadas: generación 0; meteorología 0.
- Rejilla teórica: 3,264 intervalos.
- Huecos meteorológicos: 82 timestamps.
- Huecos por inversor: de 109 a 160 timestamps.
- Ratio mediano AC/DC: 0.097845; factor DC/AC aproximado: 10.2202.
- Eventos de posible fallo: 63 registros con irradiación > 0.1 y AC = 0.
- Tramo diurno: 33,270 registros; nocturno: 35,508 (51.6%).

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
