import duckdb
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000"
DUCKDB_PATH = "data/lakehouse.duckdb"

st.set_page_config(
    page_title="Bengaluru Live Surge Lakehouse",
    layout="wide",
)

st.title("Bengaluru Live Traffic & Surge Forecasting Dashboard")
st.caption("Real-time TomTom + Open-Meteo Lakehouse | Powered by Redpanda, RustFS, DuckDB, dbt, LightGBM & FastAPI")


def surge_to_color(surge: float) -> list[int]:
    if surge >= 1.6:
        return [220, 53, 69, 200]    # Red (High surge)
    if surge >= 1.3:
        return [255, 165, 0, 200]    # Orange (Moderate surge)
    return [40, 167, 69, 200]        # Green (Normal)


@st.cache_data(ttl=60)
def fetch_latest_zones() -> pd.DataFrame:
    resp = requests.get(f"{API_URL}/zones/latest", timeout=10)
    resp.raise_for_status()
    return pd.DataFrame(resp.json()["zones"])


@st.cache_data(ttl=60)
def fetch_zone_history(zone_name: str) -> pd.DataFrame:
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


# --- Load Live Data from FastAPI ---
col_refresh, _ = st.columns([1, 5])
if col_refresh.button("Refresh Live Data"):
    st.cache_data.clear()

try:
    df = fetch_latest_zones()
except Exception as e:
    st.error(f"Could not connect to FastAPI at {API_URL}. Make sure uvicorn is running.\n\nError: {e}")
    st.stop()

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
st.dataframe(df[display_cols].sort_values("predicted_next_surge", ascending=False), use_container_width=True, hide_index=True)

st.divider()

# --- Historical Trend (DuckDB) ---
st.subheader("Zone Historical Trend (Gold Layer)")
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

# --- Sidebar: Interactive What-If Simulator ---
st.sidebar.header("What-If Surge Simulator")
st.sidebar.caption("Send custom conditions to FastAPI (`POST /predict`)")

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
    try:
        res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        res.raise_for_status()
        pred_val = res.json()["predicted_next_surge"]
        st.sidebar.success(f"Forecasted Next Surge: **{pred_val:.2f}x**")
    except Exception as e:
        st.sidebar.error(f"Prediction failed: {e}")