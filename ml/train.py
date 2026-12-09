import os
import duckdb
import joblib
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DUCKDB_PATH = "data/lakehouse.duckdb"
MODEL_OUT_PATH = "ml/surge_model.joblib"
EXPERIMENT_NAME = "bengaluru-surge-forecasting"

FEATURES = [
    "zone_id",
    "hour_of_day",
    "day_of_week",
    "is_peak_hour",
    "is_raining",
    "current_speed_kmh",
    "free_flow_speed_kmh",
    "delay_sec",
    "speed_ratio",
    "congestion_index",
    "prev_speed_ratio",
    "rolling_congestion_4w",
    "temp_c",
    "rain_mm",
]
TARGET = "next_surge_multiplier"


def load_training_data() -> pd.DataFrame:
    con = duckdb.connect(DUCKDB_PATH, read_only=True)
    try:
        query = """
            SELECT
                event_time_ist,
                zone_id,
                hour_of_day,
                day_of_week,
                is_peak_hour,
                is_raining,
                current_speed_kmh,
                free_flow_speed_kmh,
                delay_sec,
                speed_ratio,
                congestion_index,
                COALESCE(prev_speed_ratio, speed_ratio) AS prev_speed_ratio,
                rolling_congestion_4w,
                temp_c,
                rain_mm,
                LEAD(surge_multiplier, 1) OVER (
                    PARTITION BY zone_id
                    ORDER BY event_time_ist
                ) AS next_surge_multiplier
            FROM fct_zone_surge_features
            ORDER BY event_time_ist ASC
        """
        df = con.execute(query).df()
    finally:
        con.close()

    # Drop the latest row per zone where next_surge_multiplier is NULL
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    return df


def main():
    df = load_training_data()
    print(f"Loaded {len(df)} training rows from {DUCKDB_PATH}")

    if len(df) < 24:
        raise ValueError(
            f"Only {len(df)} rows available. Let producer.py + consumer.py run for a few more "
            "cycles, run `python pipeline.py`, and try again."
        )

    # Time-based 80/20 split (no random shuffling for time-series)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    params = {
        "n_estimators": 150,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 5,
        "random_state": 42,
        "verbose": -1,
    }

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="lightgbm-surge-v1"):
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(train_df))
        mlflow.log_param("test_rows", len(test_df))

        model = LGBMRegressor(**params)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
        mlflow.lightgbm.log_model(model, artifact_path="model")

        os.makedirs("ml", exist_ok=True)
        joblib.dump({"model": model, "features": FEATURES}, MODEL_OUT_PATH)

        print(f"\nModel trained and saved to {MODEL_OUT_PATH}")
        print(f"Test RMSE: {rmse:.4f} | Test MAE: {mae:.4f} | Test R2: {r2:.4f}")

        # Show top 5 most important features
        importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
        print("\nTop 5 Features:")
        print(importance.head(5))


if __name__ == "__main__":
    main()