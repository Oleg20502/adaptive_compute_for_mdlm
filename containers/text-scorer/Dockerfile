FROM python:3.11-slim
RUN pip install --no-cache-dir numpy==1.26.4
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
# The runner and pinned upstream scorer are mounted read-only at runtime.
USER 65534:65534
