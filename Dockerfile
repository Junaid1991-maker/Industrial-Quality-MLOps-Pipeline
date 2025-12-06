Use an official Python runtime as a parent image

FROM python:3.11-slim

Set environment variables for non-interactive commands

ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

Set the working directory in the container

WORKDIR /app

Copy dependency files first to leverage Docker caching (faster rebuilds)

COPY requirements.txt .

Install dependencies

RUN pip install --no-cache-dir -r requirements.txt

Copy the application code, trained model, and feature list

NOTE: You MUST run train_model.py first for the .joblib and .json files to exist!

COPY app.py .
COPY train_model.py .
COPY anomaly_detector_rf.joblib .
COPY model_features.json .

Expose the port FastAPI runs on

EXPOSE 8000

Run uvicorn when the container launches

--host 0.0.0.0 makes the app accessible outside the container

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]