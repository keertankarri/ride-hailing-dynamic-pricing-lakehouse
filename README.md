# Bengaluru Real-Time Ride-Hailing Surge Lakehouse

[![CI](https://github.com/keertankarri/ride-hailing-dynamic-pricing-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/keertankarri/ride-hailing-dynamic-pricing-lakehouse/actions/workflows/ci.yml)

An end-to-end streaming data lakehouse and machine learning system built on **100% free, live Bengaluru traffic and weather feeds**. It ingests real-time road speeds and rainfall across 12 Bengaluru zones, transforms them through a Medallion architecture, forecasts next-interval surge multipliers with **LightGBM + exact TreeSHAP explainability**, and fires real-time **Slack congestion alerts** via Kafka pub/sub fan-out.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Live Data Sources (Bengaluru - 12 Zones)"]
        TT["TomTom Traffic Flow API"]
        OM["Open-Meteo Weather API"]
    end

    subgraph Streaming["Event Streaming (Redpanda / Kafka)"]
        PROD["producer.py"]
        TOPIC(("ride_events topic"))
        CONS["consumer.py<br/>(bronze-lakehouse-consumer)"]
        ALERT["alert_consumer.py<br/>(surge-alert-consumer)"]
    end

    subgraph Lakehouse["Medallion Lakehouse (RustFS S3 + DuckDB + dbt)"]
        BRONZE[("Bronze Layer<br/>s3://lakehouse/bronze/*.parquet")]
        SILVER["Silver Layer<br/>Cleaned Traffic & Weather (dbt)"]
        GOLD["Gold Layer<br/>fct_zone_surge_features<br/>+ s3://lakehouse/gold/"]
    end

    subgraph ML["ML & Serving"]
        TRAIN["ml/train.py<br/>LightGBM + MLflow"]
        API["FastAPI (api/main.py)<br/>/zones/latest & /predict<br/>Exact TreeSHAP"]
        UI["Streamlit Dashboard<br/>PyDeck Map, SHAP & Simulator"]
        SLACK["Slack Incoming Webhook<br/>#bengaluru-surge-alerts"]
    end

    TT --> PROD
    OM --> PROD
    PROD --> TOPIC
    TOPIC --> CONS
    TOPIC --> ALERT
    ALERT -->|Speed drop alert| SLACK
    CONS --> BRONZE
    BRONZE --> SILVER
    SILVER --> GOLD
    GOLD --> TRAIN
    TRAIN --> API
    GOLD --> API
    API --> UI
    GOLD --> UI
```

---

## Key Features

* **Live Real-World Ingestion:** Polls TomTom Traffic Flow and Open-Meteo APIs across 12 Bengaluru zones (Silk Board, Bellandur, Koramangala, Indiranagar, Whitefield, Electronic City, Marathahalli, Jayanagar, and more) with zero synthetic data.
* **Kafka Multi-Consumer Fan-Out:** Two independent Redpanda consumer groups read `ride_events` simultaneously—one batches raw Parquet into the RustFS Bronze layer, while the second triggers real-time Slack alerts when zone speeds drop below `12 km/h`.
* **Medallion Lakehouse & Data Quality:** DuckDB + dbt Core builds Silver cleaned views and Gold surge feature tables (`congestion_index`, lag ratios, 4-window rolling congestion), validated by custom dbt singular tests (`assert_valid_surge_bounds`) and exported back to S3 (`s3://lakehouse/gold/`).
* **Leakage-Free Forecasting & Exact TreeSHAP:** LightGBM predicts `next_surge_multiplier` (`LEAD` target) tracked in MLflow, while FastAPI serves predictions alongside exact per-feature SHAP contributions (`pred_contrib=True`).
* **Interactive Dashboard & CI:** Streamlit app with a PyDeck Bengaluru map, historical DuckDB trends, SHAP explainability tab, and a What-If Surge Simulator, backed by `pytest`, `ruff`, `Makefile`, and GitHub Actions CI.

---

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| **Streaming & Alerts** | Redpanda (Kafka-compatible), `kafka-python`, Slack Incoming Webhooks |
| **Storage & Compute** | RustFS (S3-compatible object storage), Parquet, DuckDB |
| **Transformation & DQ** | dbt Core, SQL window functions, singular dbt tests |
| **ML & Explainability** | LightGBM (native TreeSHAP), MLflow, scikit-learn |
| **Serving & UI** | FastAPI, Pydantic, Streamlit, PyDeck, Altair |
| **Engineering & CI** | Docker Compose, `Makefile`, `pytest`, `ruff`, GitHub Actions |

---

## Surge Multiplier Formula (Gold Layer)

Because ride-hailing platforms do not publish proprietary surge APIs, the Gold dbt model engineers a realistic ground-truth proxy clamped between `1.0x` and `2.5x`:

```text
surge_multiplier = clamp(1.0 + (congestion_index * 1.2) + rain_boost + peak_boost, 1.0, 2.5)
```

* **`congestion_index`**: `1.0 - (current_speed_kmh / free_flow_speed_kmh)`
* **`rain_boost`**: `+0.25` when `rain_mm > 0`
* **`peak_boost`**: `+0.15` during Bengaluru rush hours (8–10 AM and 5–8 PM IST)

---

## Quickstart (Run Locally)

### 1. Prerequisites & Environment

```bash
git clone [https://github.com/](https://github.com/)<your-username>/ride-hailing-lakehouse.git
cd ride-hailing-lakehouse
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
TOMTOM_API_KEY=your_free_tomtom_api_key
SLACK_WEBHOOK_URL=[https://hooks.slack.com/services/YOUR/WEBHOOK/URL](https://hooks.slack.com/services/YOUR/WEBHOOK/URL)
```

### 2. Start Infrastructure

```bash
make up
```

Create a `lakehouse` bucket in RustFS Console (`http://localhost:9001`).

### 3. Run the Streaming & Serving Stack

Run these in separate terminals:

```bash
make consumer   # Terminal 1: Redpanda -> RustFS Bronze Parquet
make alerts     # Terminal 2: Redpanda -> Real-time Slack congestion alerts
make producer   # Terminal 3: Live TomTom + Open-Meteo Bengaluru producer
```

Once a few batches are collected, build the Gold layer, train LightGBM, and start the API and dashboard:

```bash
make pipeline   # dbt run + dbt test + Gold S3 export
make train      # Train LightGBM & log run to MLflow
make api        # FastAPI on [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
make dashboard  # Streamlit on http://localhost:8501
```

### 4. Local Service URLs

* **Streamlit Dashboard:** `http://localhost:8501`
* **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`
* **MLflow UI (`make mlflow`):** `http://localhost:5000`
* **Redpanda Console:** `http://localhost:8080`
* **RustFS Console:** `http://localhost:9001`

---

## Testing & Linting

```bash
make lint   # Ruff static analysis
make test   # FastAPI & surge bounds unit tests (pytest)
```

---

## Screenshots

### Live Bengaluru Surge Map & Telemetry
![Live Dashboard](docs/images/dashboard-live.png)

### Slack Congestion Alerts
![Slack Alert](docs/images/slack-alerts.png)



### dbt Lineage Graph
![dbt Lineage](docs/images/dbt-lineage.png)