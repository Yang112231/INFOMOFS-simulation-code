FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: -r requirements.txt \
    && python -m pip check \
    && mkdir -p /app/output && chown 10001:10001 /app/output
COPY simulation.py charging_data.py output_analysis.py ./
COPY example/ example/
COPY tests/ tests/
COPY verification/check_matrix.py verification/
USER 10001:10001
CMD ["python", "simulation.py", "--strategy", "preempt", "--scenario", "p6p7_s", "--runs", "2", "--horizon", "1", "--seed", "42"]
