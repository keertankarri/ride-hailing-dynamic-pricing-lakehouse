from contextlib import asynccontextmanager
from typing import Any

import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "ml/surge_model.joblib"
DUCKDB_PATH = "data/lakehouse.duckdb"

ml_artifacts: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = joblib.load(MODEL_PATH)
    ml_artifacts["model"] = bundle["model"]
    ml_artifacts["features"] = bundle["features"]
    print(f"Loaded LightGBM model from {MODEL_PATH}")
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="Bengaluru Ride-Hailing Surge Prediction API",
    version="1.1.0",
    lifespan=lifespan,
)


class SurgeRequest(BaseModel):
    zone_id: int = Field(..., ge=1, le=12, examples=[6])
    hour_of_day: int = Field(..., ge=0, le=23, examples=[18])
    day_of_week: int = Field(..., ge=0, le=6, examples=[3])
    is_peak_hour: int = Field(..., ge=0, le=1, examples=[1])
    is_raining: int = Field(..., ge=0, le=1, examples=[1])
    current_speed_kmh: float = Field(..., ge=0, examples=[12.0])
    free_flow_speed_kmh: float = Field(..., gt=0, examples=[40.0])
    delay_sec: int = Field(..., ge=0, examples=[180])
    speed_ratio: float = Field(..., ge=0.0, le=2.0, examples=[0.30])
    congestion_index: float = Field(..., ge=0.0, le=1.0, examples=[0.70])
    prev_speed_ratio: float = Field(..., ge=0.0, le=2.0, examples=[0.35])
    rolling_congestion_4w: float = Field(..., ge=0.0, le=1.0, examples=[0.65])
    temp_c: float = Field(..., examples=[24.5])
    rain_mm: float = Field(..., ge=0.0, examples=[4.2])


def clamp_surge(value: float) -> float:
    return round(min(2.5, max(1.0, float(value))), 2)


def compute_shap_breakdown(df: pd.DataFrame) -> list[dict[str, Any]]:
    model = ml_artifacts["model"]
    features = ml_artifacts["features"]
    contribs = model.predict(df[features], pred_contrib=True)

    breakdowns = []
    for row in contribs:
        feature_shaps = {
            feat: round(float(val), 4)
            for feat, val in zip(features, row[:-1])
        }
        breakdowns.append({
            "base_value": round(float(row[-1]), 4),
            "shap_contributions": feature_shaps,
        })
    return breakdowns


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": "model" in ml_artifacts,
        "feature_count": len(ml_artifacts.get("features", [])),
    }


@app.post("/predict")
def predict_surge(payload: SurgeRequest):
    if "model" not in ml_artifacts:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = ml_artifacts["features"]
    df = pd.DataFrame([payload.model_dump()])[features]
    raw_pred = ml_artifacts["model"].predict(df)[0]
    shap_info = compute_shap_breakdown(df)[0]

    return {
        "zone_id": payload.zone_id,
        "predicted_next_surge": clamp_surge(raw_pred),
        "base_value": shap_info["base_value"],
        "shap_contributions": shap_info["shap_contributions"],
    }


@app.get("/zones/latest")
def get_latest_zone_forecasts():
    if "model" not in ml_artifacts:
        raise HTTPException(status_code=503, detail="Model not loaded")

    con = duckdb.connect(DUCKDB_PATH, read_only=True)
    try:
        query = """
            WITH ranked AS (
                SELECT
                    *,
                    COALESCE(prev_speed_ratio, speed_ratio) AS prev_speed_ratio_filled,
                    ROW_NUMBER() OVER (
                        PARTITION BY zone_id
                        ORDER BY event_time_ist DESC
                    ) AS rn
                FROM fct_zone_surge_features
            )
            SELECT * FROM ranked WHERE rn = 1 ORDER BY zone_id ASC
        """
        df = con.execute(query).df()
    finally:
        con.close()

    if df.empty:
        raise HTTPException(status_code=404, detail="No Gold data found in DuckDB")

    df["prev_speed_ratio"] = df["prev_speed_ratio_filled"]
    features = ml_artifacts["features"]
    preds = ml_artifacts["model"].predict(df[features])
    shap_list = compute_shap_breakdown(df)

    results = []
    for row, pred, shap_info in zip(df.to_dict(orient="records"), preds, shap_list):
        results.append({
            "event_time_ist": str(row["event_time_ist"]),
            "zone_id": int(row["zone_id"]),
            "zone_name": row["zone_name"],
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "current_speed_kmh": float(row["current_speed_kmh"]),
            "free_flow_speed_kmh": float(row["free_flow_speed_kmh"]),
            "congestion_index": float(row["congestion_index"]),
            "temp_c": float(row["temp_c"]),
            "rain_mm": float(row["rain_mm"]),
            "current_surge": float(row["surge_multiplier"]),
            "predicted_next_surge": clamp_surge(pred),
            "base_value": shap_info["base_value"],
            "shap_contributions": shap_info["shap_contributions"],
        })

    return {"zones": results}