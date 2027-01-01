FROM python:3.11-slim

WORKDIR /app
COPY docker/producer/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Code is mounted at runtime (see docker-compose.yml) but also copied so the image works standalone
COPY producer /app/producer
COPY scripts /app/scripts

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "producer.producer"]
