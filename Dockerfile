FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml /app/
COPY src /app/src
COPY scripts /app/scripts
COPY static /app/static
COPY data /app/data
COPY artifacts /app/artifacts
COPY reports /app/reports

RUN pip install --upgrade pip \
    && pip install -r requirements.txt

EXPOSE 7000

CMD ["uvicorn", "energy_ml_app.app:app", "--host", "0.0.0.0", "--port", "7000"]

