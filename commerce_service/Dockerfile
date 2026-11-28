FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn pydantic

COPY commerce_service/ ./commerce_service/

EXPOSE 8000
CMD ["uvicorn", "commerce_service.app:app", "--host", "0.0.0.0", "--port", "8000"]
