# Streamlit dashboard for the fan-sentiment project.
#
# The image holds the code and a slim set of dependencies. The processed data is
# not baked in: run the pipeline first (python run_all.py), then mount data/.
#
#   docker build -t fan-sentiment-dashboard .
#   docker run --rm -p 8501:8501 -v "$(pwd)/data:/app/data:ro" fan-sentiment-dashboard
#   open http://localhost:8501
#
# Run the unit tests inside the same image:
#   docker run --rm fan-sentiment-dashboard python -m pytest -q tests

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes don't invalidate this layer
COPY requirements-dashboard.txt .
RUN pip install -r requirements-dashboard.txt

COPY fansent/ fansent/
COPY app/ app/
COPY tests/ tests/

# Run as a non-root user
RUN useradd --create-home appuser && mkdir -p data results && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
