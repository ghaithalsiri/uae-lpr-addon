# The base image is fixed on purpose. Newer Supervisor versions ignore build.yaml and pass
# their Alpine base as BUILD_FROM, but the models need Debian (glibc) wheels.
# python:3.12-slim-bookworm is multi-arch (amd64 + arm64).
FROM python:3.12-slim-bookworm
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    OPENCV_IO_MAX_IMAGE_PIXELS=40000000

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/uae_lpr
# Intel GPU compute runtime for OpenVINO (x86 only). Optional: if it is not
# available the add-on still runs, using OpenVINO on the CPU.
RUN if [ "$(uname -m)" = "x86_64" ]; then \
        apt-get update \
        && (apt-get install -y --no-install-recommends intel-opencl-icd ocl-icd-libopencl1 \
            || echo "WARNING: Intel OpenCL runtime not installed; Intel GPU inference disabled") \
        && rm -rf /var/lib/apt/lists/*; \
    fi

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && if [ "$(uname -m)" = "x86_64" ]; then pip install onnxruntime-openvino==1.24.1; \
       else pip install "onnxruntime>=1.20"; fi

# Bake the default models into the image so the add-on works offline.
RUN python -c "from fast_alpr import ALPR; \
[ALPR(ocr_model=m, ocr_device='cpu') for m in ('cct-s-v2-global-model', 'cct-xs-v2-global-model')]"

# Vehicle model for body type and car appearance: MobileNetV2 from the ONNX Model Zoo
# (Apache-2.0), with its pooled features added as a second output. Optional: if the
# download fails the add-on still works, without body type and appearance.
COPY tools/prepare_vehicle_model.py /tmp/
RUN mkdir -p models && ( \
        python -c "import urllib.request as u; u.urlretrieve('https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx', '/tmp/mnv2.onnx')" \
        && echo "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5  /tmp/mnv2.onnx" | sha256sum -c - \
        && pip install onnx==1.23.2 \
        && python /tmp/prepare_vehicle_model.py /tmp/mnv2.onnx models/vehicle.onnx \
        && pip uninstall -y onnx \
    ) || echo "WARNING: vehicle model not installed; body type and appearance disabled"; \
    rm -f /tmp/mnv2.onnx /tmp/prepare_vehicle_model.py

COPY app ./app

EXPOSE 8099
CMD ["python", "-m", "app.main"]

ENV UAE_LPR_VERSION=0.6.11
LABEL io.hass.type="addon" io.hass.version="0.6.11"
