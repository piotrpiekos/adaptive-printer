# Headless replication of "Utilizing a Malfunctioning 3D Printer by Modeling Its
# Dynamics with Machine Learning" (ICRA 2024). CPU only.
#
# Build:  docker build -t adaptive-printer:demo .
# Data:   bash get_data.sh      (490 MB zip, 2.7 GB unpacked in data/dataset)
# Run:    docker run --rm -v "$PWD/data/dataset:/dataset:ro" adaptive-printer:demo
# Options (-e): FILES=50 number of printer bodies, evenly spaced (0 = all 1000)
#               MODELS="naive oracle lgb independent_lgb rf independent_rf"
#               JOBS=3 models evaluated in parallel
#               OUT_DIR=/out folder for logs and per-file errors (mount it to keep them)
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src src
COPY data/simulation data/simulation
COPY docker docker

# One thread per model: the models are evaluated in parallel instead.
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN useradd --create-home demo
USER demo
CMD ["python", "docker/run_demo.py"]
