# A-HEALTH ML API
FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    AHEALTH_ENV=production AHEALTH_DB_PATH=/data/ahealth.db
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY generate_dataset.py predict.py patient_assistant.py monitoring.py general_qa.py ./
COPY service/ service/
COPY clinical_triage_model.pkl clinical_triage_model.card.json ./
RUN useradd --system --uid 10001 --home /app ahealth && mkdir -p /data && chown ahealth /data
USER ahealth
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--no-server-header"]
