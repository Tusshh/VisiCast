FROM python:3.12-slim

WORKDIR /app

# Install CPU-only PyTorch & torchvision first to keep image compact
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY scripts/ ./scripts/
COPY templates/ ./templates/
COPY static/ ./static/
COPY models/ ./models/

# Pre-download MobileNetV2 weights at build time for instant cold starts
RUN python -c "from torchvision import models; models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)"

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
