.PHONY: up down producer consumer alerts pipeline train mlflow api dashboard test lint

up:
	docker compose up -d

down:
	docker compose down

producer:
	.venv/bin/python ingestion/producer.py

consumer:
	.venv/bin/python ingestion/consumer.py

alerts:
	.venv/bin/python ingestion/alert_consumer.py

pipeline:
	.venv/bin/python pipeline.py

train:
	.venv/bin/python ml/train.py

mlflow:
	.venv/bin/mlflow ui --port 5000

api:
	.venv/bin/uvicorn api.main:app --reload --port 8000

dashboard:
	.venv/bin/streamlit run dashboard/app.py

test:
	.venv/bin/python -m pytest -v

lint:
	.venv/bin/ruff check api tests