# syntax=docker/dockerfile:1
FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /opt/wastewise/src

COPY src/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# The root .dockerignore limits the context to the application and its utilities.
COPY src/data_preparation.py .
COPY src/utils/ ./utils/
COPY src/main.py .

EXPOSE 7860
CMD ["python", "main.py"]
