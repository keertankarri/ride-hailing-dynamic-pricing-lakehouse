import os
from datetime import datetime, timedelta, timezone

import joblib
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DUCKDB_PATH = "data/lakehouse.duckdb"
MODEL_PATH = "ml/surge_model.joblib"
IST = timezone(timedelta(hours=5, minutes=30))

BENGALURU_ZONES = [
    {"zone_id": 1, "zone_name": "Silk Board", "lat": 12.9177, "lon": 77.6238},
    {"zone_id": 2, "zone_name": "Koramangala", "lat": 12.9352, "lon": 77.6245},
    {"zone_id": 3, "zone_name": "Indiranagar", "lat": 12.9784, "lon": 77.6408},
    {"zone_id": 4, "zone_name": "Whitefield", "lat": 12.9698, "lon": 77.7500},
    {"zone_id": 5, "zone_name": "Electronic City", "lat": 12.8456, "lon": 77.6603},
    {"zone_id": 6, "zone_name": "Hebbal", "lat": 13.0358, "lon": 77.5970},
    {"zone_id": 7, "zone_name": "MG Road", "lat": 12.9756, "lon": 77.6066},
    {"zone_id": 8, "zone_name": "Marathahalli", "lat": 12.9591, "lon": 77.6974},
    {"zone_id": 9, "zone_name": "Bellandur", "lat": 12.9255, "lon": 77.6762},
    {"zone_id": 10, "zone_name": "Kempegowda Airport", "lat": 13.1986, "lon": 77.7066},
    {"zone_id": 11, "zone_name": "Jayanagar", "lat": 12.9250, "lon": 77.5938},
    {"zone_id": 12, "zone_name": "HSR Layout", "lat": 12.9121, "lon": 77.6446},
]

DEFAULT_FEATURES = [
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

st.set_page_config(
    page_title="Bengaluru Live Surge Lakehouse",
    layout="wide",
)

st.title("Bengaluru Live Traffic & Surge Forecasting Dashboard")
st.caption("Real-time TomTom + Open-Meteo Lakehouse | Powered by Redpanda, RustFS, DuckDB, dbt, LightGBM & FastAPI")


def clamp_surge(val: float) -> float:
    return round(max(1.0, min(2.5, float(val))), 2)


def surge_to_color(surge: float) -> list[int]:
    if surge >= 1.6:
        return [220, 53, 69, 200]    # Red (High surge)
    if surge >= 1.3:
        return [255, 165, 0, 200]    # Orange (Moderate surge)
    return [40, 167, 69, 200]        # Green (Normal)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, DEFAULT_FEATURES
    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict):
        model = artifact["model"]
        features = artifact.get("features", DEFAULT_FEATURES)
    else:
        model = artifact
        features = list(getattr(model, "feature_name_", [])) or DEFAULT_FEATURES
    return model, features


def predict_in_process(payload: dict) -> float:
    model, features = load_model()
    if model is not None:
        X = pd.DataFrame([{col: payload.get(col, 0) for col in features}])
        return clamp_surge(model.predict(X)[0])
    # Fallback heuristic if model artifact is missing
    base = 1.0 + payload["congestion_index"] * 1.15
    if payload["is_raining"]:
        base += 0.20
    if payload["is_peak_hour"]:
        base += 0.15
    return clamp_surge(base)


def get_tomtom_key() -> str:
    try:
        if "TOMTOM_API_KEY" in st.secrets:
            return st.secrets["TOMTOM_API_KEY"]
    except Exception:
        pass
    return os.getenv("TOMTOM_API_KEY", "")


@st.cache_data(ttl=120)
def fetch_cloud_live_zones() -> tuple[pd.DataFrame, str]:
    now_ist = datetime.now(IST)
    hour_of_day = now_ist.hour
    day_of_week = (now_ist.weekday() + 1) % 7  # 0=Sun .. 6=Sat
    is_peak_hour = 1 if hour_of_day in [8, 9, 10, 17, 18, 19, 20] else 0

    # 1. Live Bengaluru weather from Open-Meteo (free, no key needed)
    temp_c, rain_mm = 26.0, 0.0
    try:
        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": 12.9716,
                "longitude": 77.5946,
                "current": "temperature_2m,rain",
            },
            timeout=6,
        )
        if w_resp.ok:
            curr = w_resp.json().get("current", {})
            temp_c = float(curr.get("temperature_2m", 26.0))
            rain_mm = float(curr.get("rain", 0.0))
    except Exception:
        pass

    is_raining = 1 if rain_mm > 0 else 0
    tomtom_key = get_tomtom_key()
    used_live_tomtom = False
    rows = []

    for idx, z in enumerate(BENGALURU_ZONES):
        curr_speed = round(max(12.0, 34.0 - (idx % 5) * 4.5 - (6.0 if is_peak_hour else 0.0)), 1)
        free_speed = 42.0

        if tomtom_key:
            try:
                t_resp = requests.get(
                    "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json",
                    params={"point": f"{z['lat']},{z['lon']}", "key": tomtom_key},
                    timeout=6,
                )
                if t_resp.ok:
                    flow = t_resp.json().get("flowSegmentData", {})
                    curr_speed = float(flow.get("currentSpeed", curr_speed))
                    free_speed = max(1.0, float(flow.get("freeFlowSpeed", free_speed)))
                    used_live_tomtom = True
            except Exception:
                pass

        speed_ratio = round(min(2.0, curr_speed / max(1.0, free_speed)), 3)
        congestion_idx = round(max(0.0, min(1.0, 1.0 - speed_ratio)), 3)
        delay_sec = int(max(0, (free_speed - curr_speed) * 5))
        current_surge = clamp_surge(
            1.0 + congestion_idx * 1.15 + (0.20 if is_raining else 0.0) + (0.15 if is_peak_hour else 0.0)
        )

        payload = {
            "zone_id": z["zone_id"],
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_peak_hour": is_peak_hour,
            "is_raining": is_raining,
            "current_speed_kmh": curr_speed,
            "free_flow_speed_kmh": free_speed,
            "delay_sec": delay_sec,
            "speed_ratio": speed_ratio,
            "congestion_index": congestion_idx,
            "prev_speed_ratio": speed_ratio,
            "rolling_congestion_4w": congestion_idx,
            "temp_c": temp_c,
            "rain_mm": rain_mm,
        }
        predicted_next = predict_in_process(payload)

        rows.append(
            {
                "zone_id": z["zone_id"],
                "zone_name": z["zone_name"],
                "lat": z["lat"],
                "lon": z["lon"],
                "event_time_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S"),
                "current_speed_kmh": curr_speed,
                "free_flow_speed_kmh": free_speed,
                "congestion_index": congestion_idx,
                "rain_mm": rain_mm,
                "current_surge": current_surge,
                "predicted_next_surge": predicted_next,
            }
        )

    source_mode = "cloud_live" if used_live_tomtom else "cloud_demo"
    return pd.DataFrame(rows), source_mode


@st.cache_data(ttl=60)
def fetch_latest_zones() -> tuple[pd.DataFrame, str]:
    try:
        resp = requests.get(f"{API_URL}/zones/latest", timeout=3)
        resp.raise_for_status()
        return pd.DataFrame(resp.json()["zones"]), "fastapi"
    except Exception:
        return fetch_cloud_live_zones()


@st.cache_data(ttl=60)
def fetch_zone_history(zone_name: str) -> pd.DataFrame:
    import duckdb

    con = duckdb.connect(DUCKDB_PATH, read_only=True)
    try:
        query = """
            SELECT
                event_time_ist,
                current_speed_kmh,
                surge_multiplier
            FROM fct_zone_surge_features
            WHERE zone_name = ?
            ORDER BY event_time_ist ASC
        """
        return con.execute(query, [zone_name]).df()
    finally:
        con.close()


# --- Load Live Data (FastAPI local OR Cloud Standalone) ---
col_refresh, col_badge = st.columns([1, 5])
if col_refresh.button("Refresh Live Data"):
    st.cache_data.clear()

df, mode = fetch_latest_zones()

if mode == "fastapi":
    col_badge.success("Connected to local FastAPI + DuckDB Lakehouse")
elif mode == "cloud_live":
    col_badge.info("Cloud Standalone Mode — Live TomTom Traffic + Open-Meteo Weather + In-Process LightGBM")
else:
    col_badge.warning("Cloud Demo Mode — Add `TOMTOM_API_KEY` in Streamlit Secrets for live TomTom traffic")

# --- Top KPI Row ---
avg_surge = df["current_surge"].mean()
avg_pred = df["predicted_next_surge"].mean()
top_zone = df.loc[df["current_surge"].idxmax()]
avg_speed = df["current_speed_kmh"].mean()
max_rain = df["rain_mm"].max()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Avg Current Surge", f"{avg_surge:.2f}x", delta=f"{avg_pred - avg_surge:+.2f}x next")
k2.metric("Highest Surge Zone", top_zone["zone_name"], f"{top_zone['current_surge']:.2f}x")
k3.metric("Avg Bengaluru Speed", f"{avg_speed:.1f} km/h")
k4.metric("Live Rainfall", f"{max_rain:.1f} mm", "Raining" if max_rain > 0 else "Dry")

st.divider()

# --- Map + Current vs Predicted Comparison ---
left_col, right_col = st.columns([1.3, 1])

with left_col:
    st.subheader("Live Bengaluru Surge Map")
    map_df = df.copy()
    map_df["color"] = map_df["predicted_next_surge"].apply(surge_to_color)
    map_df["radius"] = map_df["predicted_next_surge"] * 650

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius="radius",
        pickable=True,
    )
    view_state = pdk.ViewState(latitude=12.9716, longitude=77.6412, zoom=10.5, pitch=0)
    tooltip = {
        "html": (
            "<b>{zone_name}</b><br/>"
            "Speed: {current_speed_kmh} / {free_flow_speed_kmh} km/h<br/>"
            "Current Surge: <b>{current_surge}x</b><br/>"
            "Predicted Next: <b>{predicted_next_surge}x</b>"
        ),
        "style": {"backgroundColor": "#1e1e1e", "color": "white"},
    }
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip))

with right_col:
    st.subheader("Current vs. Forecasted Surge")
    chart_df = df.set_index("zone_name")[["current_surge", "predicted_next_surge"]]
    chart_df.columns = ["Current Surge", "Predicted Next"]
    st.bar_chart(chart_df)

# --- Live Zone Table ---
st.subheader("Live Zone Telemetry")
display_cols = [
    "event_time_ist",
    "zone_name",
    "current_speed_kmh",
    "free_flow_speed_kmh",
    "congestion_index",
    "rain_mm",
    "current_surge",
    "predicted_next_surge",
]
st.dataframe(
    df[display_cols].sort_values("predicted_next_surge", ascending=False),
    use_container_width=True,
    hide_index=True,
)

st.divider()

# --- Historical Trend (DuckDB) ---
st.subheader("Zone Historical Trend (Gold Layer)")
if os.path.exists(DUCKDB_PATH):
    selected_zone = st.selectbox("Select Bengaluru Zone", df["zone_name"].tolist())
    try:
        hist_df = fetch_zone_history(selected_zone)
        if not hist_df.empty:
            hist_df = hist_df.set_index("event_time_ist")
            c1, c2 = st.columns(2)
            with c1:
                st.caption(f"{selected_zone} — Surge Multiplier Over Time")
                st.line_chart(hist_df["surge_multiplier"])
            with c2:
                st.caption(f"{selected_zone} — Speed (km/h) Over Time")
                st.line_chart(hist_df["current_speed_kmh"])
        else:
            st.info("No historical rows yet for this zone.")
    except Exception as e:
        st.warning(f"Could not load DuckDB history (database may be updating): {e}")
else:
    st.info("Historical DuckDB Gold time-series charts are available when running the full local Docker + Redpanda + DuckDB lakehouse stack.")

# --- Sidebar: Interactive What-If Simulator ---
st.sidebar.header("What-If Surge Simulator")
st.sidebar.caption("Powered by FastAPI (`POST /predict`) locally or in-process LightGBM on Cloud")

zone_map = dict(zip(df["zone_name"], df["zone_id"]))
sim_zone_name = st.sidebar.selectbox("Zone", list(zone_map.keys()))
sim_hour = st.sidebar.slider("Hour of Day (IST)", 0, 23, 18)
sim_dow = st.sidebar.slider("Day of Week (0=Sun, 6=Sat)", 0, 6, 4)
sim_free_speed = st.sidebar.slider("Free-Flow Speed (km/h)", 20.0, 70.0, 40.0)
sim_curr_speed = st.sidebar.slider("Current Speed (km/h)", 5.0, 70.0, 14.0)
sim_rain = st.sidebar.slider("Rainfall (mm)", 0.0, 20.0, 3.0)
sim_temp = st.sidebar.slider("Temperature (°C)", 15.0, 40.0, 25.0)

if st.sidebar.button("Predict Next Surge", type="primary"):
    speed_ratio = round(min(2.0, sim_curr_speed / sim_free_speed), 3)
    congestion_idx = round(max(0.0, min(1.0, 1.0 - speed_ratio)), 3)
    payload = {
        "zone_id": int(zone_map[sim_zone_name]),
        "hour_of_day": sim_hour,
        "day_of_week": sim_dow,
        "is_peak_hour": 1 if sim_hour in [8, 9, 10, 17, 18, 19, 20] else 0,
        "is_raining": 1 if sim_rain > 0 else 0,
        "current_speed_kmh": sim_curr_speed,
        "free_flow_speed_kmh": sim_free_speed,
        "delay_sec": int(max(0, (sim_free_speed - sim_curr_speed) * 5)),
        "speed_ratio": speed_ratio,
        "congestion_index": congestion_idx,
        "prev_speed_ratio": speed_ratio,
        "rolling_congestion_4w": congestion_idx,
        "temp_c": sim_temp,
        "rain_mm": sim_rain,
    }
    if mode == "fastapi":
        try:
            res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            res.raise_for_status()
            pred_val = res.json()["predicted_next_surge"]
            st.sidebar.success(f"Forecasted Next Surge: **{pred_val:.2f}x**")
        except Exception as e:
            st.sidebar.error(f"Prediction failed: {e}")
    else:
        pred_val = predict_in_process(payload)
        st.sidebar.success(f"Forecasted Next Surge: **{pred_val:.2f}x**")
