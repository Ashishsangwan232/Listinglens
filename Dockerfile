# CPU image for serving (used by Render). Build:  docker build -t listing-checker .
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# trained models are too big for git: download them from the v1.0 GitHub Release.
# Only what serving needs: the photo-title model and the small AI-image detector
# (the optional 517 MB review-sentiment model is skipped; reviews fall back to the built-in lexicon).
ARG MODEL_BASE=https://github.com/himanshii26/listinglens/releases/download/v1.0
RUN mkdir -p runs /tmp/m && for n in fusion_effb0_distilbert ai_detector; do \
      python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$MODEL_BASE/$n.zip" /tmp/$n.zip \
      && python -m zipfile -e /tmp/$n.zip /tmp/m/$n && rm /tmp/$n.zip \
      && d=/tmp/m/$n && if [ -d "$d/$n" ]; then d="$d/$n"; fi && mv "$d" runs/$n; \
    done && rm -rf /tmp/m && ls -la runs/*

COPY src ./src
COPY app ./app
ENV MODEL_PATH=/app/runs/fusion_effb0_distilbert/best.pt
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
