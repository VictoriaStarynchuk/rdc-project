FROM python:3.12-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY rdc/ ./rdc/
COPY api/ ./api/
COPY db/ ./db/
COPY web/ ./web/

COPY data/export/ ./data/export/

COPY data/geo/ ./data/geo/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
