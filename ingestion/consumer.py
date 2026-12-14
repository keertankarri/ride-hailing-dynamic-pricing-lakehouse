import io
import json
from datetime import datetime, timezone
import boto3
import pandas as pd
from kafka import KafkaConsumer

TOPIC = "ride_events"
BROKER = "localhost:19092"
GROUP_ID = "bronze-lakehouse-consumer"

S3_ENDPOINT = "http://localhost:9000"
S3_ACCESS_KEY = "admin"
S3_SECRET_KEY = "password123"
BUCKET = "lakehouse"
PREFIX = "bronze/trips"

BATCH_SIZE = 12  # Upload 1 Parquet file per live Bengaluru sweep


def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        region_name="us-east-1",
    )


def upload_batch(s3_client, records, batch_num):
    df = pd.DataFrame(records)
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False, engine="pyarrow")
    buffer.seek(0)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    key = f"{PREFIX}/bengaluru_{ts}_batch{batch_num}.parquet"

    s3_client.put_object(Bucket=BUCKET, Key=key, Body=buffer.getvalue())
    print(f"Uploaded {len(records)} rows -> s3://{BUCKET}/{key}")


def main():
    s3_client = get_s3_client()
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=[BROKER],
        group_id=GROUP_ID,
        auto_offset_reset="earliest",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )

    buffer = []
    batch_num = 1
    print(f"Listening on topic '{TOPIC}' (batch size: {BATCH_SIZE})...")

    try:
        for message in consumer:
            buffer.append(message.value)
            if len(buffer) >= BATCH_SIZE:
                upload_batch(s3_client, buffer, batch_num)
                buffer.clear()
                batch_num += 1
    except KeyboardInterrupt:
        print("\nStopping consumer...")
        if buffer:
            upload_batch(s3_client, buffer, batch_num)
    finally:
        consumer.close()
        print("Consumer closed.")


if __name__ == "__main__":
    main()