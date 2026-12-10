import json
import os
import requests
from dotenv import load_dotenv
from kafka import KafkaConsumer

load_dotenv()

TOPIC = "ride_events"
BROKER = "localhost:19092"
GROUP_ID = "surge-alert-consumer"  # Different group_id = independent copy of the stream

SPEED_THRESHOLD_KMH = 12.0
PRIORITY_ZONES = {"Silk Board", "Bellandur", "Marathahalli", "Koramangala", "Indiranagar"}
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")


def send_alert(event: dict):
    zone = event["zone_name"]
    speed = event["current_speed_kmh"]
    free_flow = event["free_flow_speed_kmh"]
    rain = event["rain_mm"]
    ts = event["event_time_ist"]
    tag = "PRIORITY HOTSPOT" if zone in PRIORITY_ZONES else "CONGESTION ALERT"

    message = (
        f"[{tag}] {zone} dropped to {speed} km/h (free-flow: {free_flow} km/h) "
        f"| Rain: {rain} mm | Time: {ts} IST"
    )
    print(f"\n>>> ALERT: {message}")

    if SLACK_WEBHOOK_URL:
        try:
            resp = requests.post(
                SLACK_WEBHOOK_URL,
                json={"text": f":rotating_light: {message}"},
                timeout=10,
            )
            resp.raise_for_status()
            print("    Slack notification sent.")
        except Exception as e:
            print(f"    Slack webhook error: {e}")


def main():
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=[BROKER],
        group_id=GROUP_ID,
        auto_offset_reset="latest",  # Alert only on live incoming events
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )

    mode = "Slack + Terminal" if SLACK_WEBHOOK_URL else "Terminal only (set SLACK_WEBHOOK_URL in .env for Slack)"
    print(f"Surge Alert Consumer listening on '{TOPIC}' (threshold < {SPEED_THRESHOLD_KMH} km/h | {mode})...")

    try:
        for message in consumer:
            event = message.value
            if event.get("current_speed_kmh", 999) < SPEED_THRESHOLD_KMH:
                send_alert(event)
    except KeyboardInterrupt:
        print("\nAlert consumer stopped.")
    finally:
        consumer.close()


if __name__ == "__main__":
    main()