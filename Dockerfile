# DocuRAG API imaji.
#   docker compose up --build          (API + PostgreSQL/pgvector, bkz. docker-compose.yml)
#
# Katman sirasi bilincli: en az degisen (sistem, bagimliliklar, modeller) en
# ustte -- kod degistiginde sadece son katmanlar yeniden kurulur, torch ve
# modeller (~2 GB) tekrar indirilmez.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models/hf \
    TIKTOKEN_CACHE_DIR=/opt/models/tiktoken

WORKDIR /app

# 1) Bagimliliklar. torch CPU indeksinden: sunucuda GPU yok, CUDA'li surum
#    imaja gereksiz yere ~2 GB ekler.
COPY requirements-api.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 \
 && pip install -r requirements-api.txt

# 2) Modeller imaja gomulur (calisma aninda indirme yok). Sadece model
#    adlarinin tanimli oldugu iki dosya kopyalanir: diger kod degisiklikleri
#    bu katmani gecersiz kilmaz.
COPY src/embedder.py src/retrieval.py src/
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py
# Calisirken Hugging Face'e hic baglanma (hiz + veri disari gitmesin).
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 3) Uygulama kodu
COPY src/ src/
COPY app/api.py app/
COPY config/settings.yaml config/
COPY scripts/ scripts/

# 4) root olmayan kullanici: konteyner ele gecirilse bile yetkiler sinirli.
RUN useradd --create-home --uid 1000 docurag \
 && mkdir -p data/raw_docs/uploads data/processed \
 && chown -R docurag:docurag /app/data
USER docurag

EXPOSE 8000

# /health 200 donmezse (orn. veritabani yok) Docker konteyneri "unhealthy" isaretler.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# Bir ters vekil (reverse proxy / bulut yuk dengeleyici) arkasinda gercek
# istemci IP'sini (istek siniri icin) gormek isterseniz FORWARDED_ALLOW_IPS
# ortam degiskenini vekilin IP'sine ayarlayin (uvicorn bunu kendisi okur).
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
