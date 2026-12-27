import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "AC_POWER", "DC_POWER", "IRRADIATION", "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE", "TEMP_DIFF", "HOUR_SIN", "HOUR_COS",
]


def _parse_grid_and_dates(frame: pd.DataFrame, fmt: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["DATE_TIME"] = pd.to_datetime(frame["DATE_TIME"], format=fmt)
    frame = frame.drop_duplicates(subset=["DATE_TIME", "SOURCE_KEY"])
    return frame


def prepare_data(config_path: str = "configs/default.yaml") -> dict:
    root = Path.cwd()
    config = yaml.safe_load((root / config_path).read_text(encoding="utf-8"))
    paths = config["paths"]
    generation = pd.read_csv(root / paths["generation"])
    weather = pd.read_csv(root / paths["weather"])

    generation_raw_rows = len(generation)
    weather_raw_rows = len(weather)
    generation = _parse_grid_and_dates(generation, "%d-%m-%Y %H:%M")
    weather = _parse_grid_and_dates(weather, "%m/%d/%Y %H:%M")

    theoretical = pd.date_range(generation["DATE_TIME"].min(), generation["DATE_TIME"].max(), freq="15min")
    weather_counts = weather.groupby("SOURCE_KEY")["DATE_TIME"].nunique()
    weather_missing = len(theoretical) - int(weather_counts.max())
    missing_by_inverter = {}
    for inverter, group in generation.groupby("SOURCE_KEY"):
        missing_by_inverter[inverter] = len(theoretical) - group["DATE_TIME"].nunique()

    weather_values = weather.drop(columns=["PLANT_ID", "SOURCE_KEY"])
    merged = generation.merge(
        weather_values.rename(columns={"DATE_TIME": "DATE_TIME"}),
        on="DATE_TIME",
        how="left",
    )
    merged = merged.sort_values(["SOURCE_KEY", "DATE_TIME"])

    for inverter, group in merged.groupby("SOURCE_KEY", sort=False):
        idx = group.index
        for column in ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION",
                       "DC_POWER", "AC_POWER"]:
            merged.loc[idx, column] = merged.loc[idx, column].interpolate(
                limit=2, limit_direction="both"
            )

    merged["TEMP_DIFF"] = merged["MODULE_TEMPERATURE"] - merged["AMBIENT_TEMPERATURE"]
    minutes = merged["DATE_TIME"].dt.hour * 60 + merged["DATE_TIME"].dt.minute
    angle = 2 * np.pi * minutes / (24 * 60)
    merged["HOUR_SIN"] = np.sin(angle)
    merged["HOUR_COS"] = np.cos(angle)

    inverter_ids = sorted(merged["SOURCE_KEY"].unique())
    inverter_to_id = {value: index for index, value in enumerate(inverter_ids)}

    history = config["data"]["history_steps"]
    horizon = config["data"]["horizon_steps"]
    stride = config["data"]["stride"]
    X_parts, y_parts, inv_parts, time_parts = [], [], [], []

    train_end = pd.Timestamp(config["data"]["split_train_end"])
    val_end = pd.Timestamp(config["data"]["split_val_end"])

    for inverter in inverter_ids:
        frame = merged[merged["SOURCE_KEY"] == inverter].sort_values("DATE_TIME").set_index("DATE_TIME")
        frame = frame.reindex(theoretical)
        for column in FEATURE_NAMES:
            frame[column] = frame[column].interpolate(method="time", limit=2, limit_direction="both")
        frame = frame.dropna(subset=FEATURE_NAMES)
        values = frame[FEATURE_NAMES].to_numpy(np.float32)
        targets = frame["AC_POWER"].to_numpy(np.float32)
        for end in range(history, len(frame) - horizon + 1, stride):
            end_time = frame.index[end - 1]
            future_start = end
            future_end = end + horizon
            if future_end > len(frame):
                continue
            X_parts.append(values[end - history:end])
            y_parts.append(targets[future_start:future_end])
            inv_parts.append(inverter_to_id[inverter])
            time_parts.append(end_time)

    X = np.asarray(X_parts, dtype=np.float32).transpose(0, 2, 1)
    y = np.asarray(y_parts, dtype=np.float32)
    inverter_ids_array = np.asarray(inv_parts, dtype=np.int64)
    window_times = pd.to_datetime(np.asarray(time_parts))

    train_mask = window_times.normalize() <= train_end
    val_mask = (window_times.normalize() > train_end) & (window_times.normalize() <= val_end)
    test_mask = window_times.normalize() > val_end

    scaler = StandardScaler()
    train_flat = X[train_mask].transpose(0, 2, 1).reshape(-1, len(FEATURE_NAMES))
    scaler.fit(train_flat)
    X_scaled = X.transpose(0, 2, 1).copy()
    X_scaled = scaler.transform(X_scaled.reshape(-1, len(FEATURE_NAMES))).reshape(
        X.shape[0], history, len(FEATURE_NAMES)
    ).transpose(0, 2, 1).astype(np.float32)

    processed = root / paths["processed"]
    processed.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        processed, X=X_scaled, y=y, inverter_ids=inverter_ids_array,
        window_times=window_times.astype("datetime64[ns]").astype(np.int64),
        train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
    )
    (root / "artifacts").mkdir(exist_ok=True)
    joblib.dump(scaler, root / paths["scaler"])

    ac = merged["AC_POWER"].fillna(0)
    dc = merged["DC_POWER"].replace(0, np.nan)
    ratio = (ac / dc).replace([np.inf, -np.inf], np.nan).dropna()
    failures = ((merged["IRRADIATION"] > 0.1) & (merged["AC_POWER"] == 0)).sum()
    daytime_records = (merged["IRRADIATION"] > 0.05).sum()
    nighttime_records = len(merged) - daytime_records

    audit = {
        "generation_rows": generation_raw_rows,
        "weather_rows": weather_raw_rows,
        "generation_duplicates": int(generation_raw_rows - len(generation)),
        "weather_duplicates": int(weather_raw_rows - len(weather)),
        "theoretical_weather_intervals": len(theoretical),
        "weather_missing_timestamps": weather_missing,
        "missing_by_inverter": {key: int(value) for key, value in missing_by_inverter.items()},
        "missing_by_inverter_range": [int(min(missing_by_inverter.values())),
                                       int(max(missing_by_inverter.values()))],
        "ac_dc_median_ratio": float(ratio.median()),
        "dc_ac_scale_factor": float(1.0 / ratio.median()),
        "inverter_failure_events": int(failures),
        "daylight_records": int(daytime_records),
        "night_records": int(nighttime_records),
        "night_fraction": float(nighttime_records / len(merged)),
        "train_dates": "2020-05-15 to 2020-06-07",
        "val_dates": "2020-06-08 to 2020-06-12",
        "test_dates": "2020-06-13 to 2020-06-17",
        "inverters": inverter_ids,
        "feature_names": FEATURE_NAMES,
        "window_count": len(X),
    }
    (root / paths["audit"]).write_text(json.dumps(audit, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(ac, bins=60, color="#9aa0a6")
    axes[0].set_title("Antes: AC_POWER (kW)")
    axes[0].set_xlabel("kW")
    axes[1].hist(X_scaled[:, 0].ravel(), bins=60, color="#2a9d8f")
    axes[1].set_title("Después: AC_POWER escalado")
    axes[1].set_xlabel("desviaciones estándar")
    fig.suptitle("M1 - Comparación antes/después del preprocesado")
    fig.tight_layout()
    fig.savefig(root / "artifacts/m1_preprocessing_before_after.png", dpi=160)
    plt.close(fig)

    return audit


if __name__ == "__main__":
    print(json.dumps(prepare_data(), indent=2))
