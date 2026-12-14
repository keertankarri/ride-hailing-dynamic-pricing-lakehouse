import json
import os
import time
from datetime import datetime, timezone, timedelta
import requests
from dotenv import load_dotenv
from kafka import KafkaProducer

load_dotenv()

TOPIC = "ride_events"
BROKER = "localhost:19092"
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY")
POLL_INTERVAL_SEC = 600  # Poll every 10 minutes (~1,728 calls/day, well within free limit)

IST = timezone(timedelta(hours=5, minutes=30))

BENGALURU_ZONES = [
    {"id": 1, "name": "Koramangala", "lat": 12.9352, "lon": 77.6245},
    {"id": 2, "name": "Indiranagar", "lat": 12.9784, "lon": 77.6408},
    {"id": 3, "name": "Whitefield", "lat": 12.9698, "lon": 77.7500},
    {"id": 4, "name": "Electronic City", "lat": 12.8399, "lon": 77.6770},
    {"id": 5, "name": "HSR Layout", "lat": 12.9121, "lon": 77.6446},
    {"id": 6, "name": "Silk Board", "lat": 12.9172, "lon": 77.6228},
    {"id": 7, "name": "MG Road", "lat": 12.9756, "lon": 77.6066},
    {"id": 8, "name": "Kempegowda Airport (KIA)", "lat": 13.1986, "lon": 77.7066},
    {"id": 9, "name": "Marathahalli", "lat": 12.9591, "lon": 77.6974},
    {"id": 10, "name": "Hebbal", "lat": 13.0358, "lon": 77.5970},
    {"id": 11, "name": "Jayanagar", "lat": 12.9308, "lon": 77.5838},
    {"id": 12, "name": "Bellandur", "lat": 12.9259, "lon": 77.6762},
]


def fetch_weather(lat, lon):
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}&current=temperature_2m,precipitation,rain"
    )
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    current = resp.json().get("current", {})
    return {
        "temp_c": current.get("temperature_2m", 0.0),
        "rain_mm": current.get("rain", 0.0),
    }


def fetch_traffic(lat, lon):
    url = (
        f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
        f"?point={lat},{lon}&key={TOMTOM_API_KEY}"
    )
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    flow = resp.json().get("flowSegmentData", {})
    return {
        "current_speed_kmh": flow.get("currentSpeed", 0),
        "free_flow_speed_kmh": flow.get("freeFlowSpeed", 1),
        "current_travel_time_sec": flow.get("currentTravelTime", 0),
        "free_flow_travel_time_sec": flow.get("freeFlowTravelTime", 1),
        "confidence": flow.get("confidence", 0.0),
    }


def main():
    if not TOMTOM_API_KEY:
        raise ValueError("Missing TOMTOM_API_KEY in .env file!")

    producer = KafkaProducer(
        bootstrap_servers=[BROKER],
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print("Starting live Bengaluru traffic + weather producer...")
    try:
        while True:
            now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
            weather = fetch_weather(12.9352, 77.6245)

            for zone in BENGALURU_ZONES:
                try:
                    traffic = fetch_traffic(zone["lat"], zone["lon"])
                    speed_ratio = round(
                        traffic["current_speed_kmh"] / max(traffic["free_flow_speed_kmh"], 1), 3
                    )
                    event = {
                        "event_time_ist": now_ist,
                        "zone_id": zone["id"],
                        "zone_name": zone["name"],
                        "lat": zone["lat"],
                        "lon": zone["lon"],
                        **traffic,
                        "speed_ratio": speed_ratio,
                        **weather,
                    }
                    producer.send(TOPIC, value=event)
                    print(
                        f"[{now_ist}] {zone['name']}: "
                        f"{traffic['current_speed_kmh']}/{traffic['free_flow_speed_kmh']} km/h "
                        f"(ratio={speed_ratio}, rain={weather['rain_mm']}mm)"
                    )
                except Exception as e:
                    print(f"Error fetching {zone['name']}: {e}")

            producer.flush()
            print(f"Batch sent. Sleeping {POLL_INTERVAL_SEC}s...\n")
            time.sleep(POLL_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("\nLive producer stopped.")
    finally:
        producer.close()


if __name__ == "__main__":
    main()