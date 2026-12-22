# Build from the repo root: docker build -f backend/Dockerfile -t food-api .
FROM python:3.11-slim
WORKDIR /srv
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/__init__.py src/paths.py src/nutrition.py src/recognize.py src/
COPY backend/__init__.py backend/
COPY backend/app backend/app
COPY data/nutrition/food101.csv data/nutrition/
COPY models/classifier.onnx models/classifier.json models/
RUN useradd -m app
USER app
EXPOSE 7860
# --proxy-headers: on a Hugging Face Space requests arrive through a proxy; without it the rate limit uses the proxy's
# address for every visitor. "*" is safe because the container can only be reached through the Space proxy.
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
