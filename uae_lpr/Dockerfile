ARG BUILD_FROM=python:3.12-slim-bookworm
FROM ${BUILD_FROM}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/uae_lpr
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the default models into the image so the add-on works offline.
RUN python -c "from fast_alpr import ALPR; \
[ALPR(ocr_model=m, ocr_device='cpu') for m in ('cct-s-v2-global-model', 'cct-xs-v2-global-model')]"

COPY app ./app

EXPOSE 8099
CMD ["python", "-m", "app.main"]

LABEL io.hass.type="addon" io.hass.version="0.1.0"
