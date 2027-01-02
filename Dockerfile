FROM python:3.13-slim AS packages
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# CPU build of torch first, so that no later requirement pulls the CUDA one.
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-tts.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-tts.txt
# Not needed to run the service.
RUN rm -rf /opt/venv/lib/python3.13/site-packages/torch/test /opt/venv/lib/python3.13/site-packages/torch/include \
    && pip uninstall -y pip

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY --from=packages /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
# Canary and the French voice are always there; add the rest with --build-arg PARAKEET=1, COHERE=1 or ENGLISH=1.
ARG PARAKEET=0
ARG COHERE=0
COPY scripts/fetch_canary.py scripts/fetch_model.py scripts/fetch_cohere.py ./
RUN python fetch_canary.py && rm -rf /root/.cache /app/model-canary/.cache
RUN if [ "$PARAKEET" = 1 ]; then python fetch_model.py && rm -rf /root/.cache /app/model/.cache; fi
RUN if [ "$COHERE" = 1 ]; then python fetch_cohere.py && rm -rf /root/.cache /app/model-cohere/.cache; fi
ENV HF_HOME=/app/hf HF_HUB_DISABLE_TELEMETRY=1
ARG ENGLISH=0
COPY scripts/fetch_pocket.py .
RUN python fetch_pocket.py && rm -rf /root/.cache
COPY src/server.py src/spoken.py src/index.html ./
# onnxruntime sends usage telemetry to Microsoft unless told not to.
ENV HF_HUB_OFFLINE=1 ORT_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
USER 1000:1000
EXPOSE 3014
CMD ["python", "server.py"]
