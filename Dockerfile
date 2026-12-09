# CPU image for serving. Build after training:  docker build -t listing-checker .
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app ./app
# copy only what serving needs from the trained run
COPY runs/fusion_effb0_distilbert/best.pt runs/fusion_effb0_distilbert/best.pt
COPY runs/fusion_effb0_distilbert/text_encoder runs/fusion_effb0_distilbert/text_encoder
ENV MODEL_PATH=/app/runs/fusion_effb0_distilbert/best.pt
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
