# Base
FROM debian:bookworm-slim
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev \
        nodejs npm build-essential && \
    ln -s /usr/bin/python3 /usr/local/bin/python && \
    rm -rf /var/lib/apt/lists/* && apt-get clean

WORKDIR /app

# Python deps
COPY backend/requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

# Node deps (install first for better caching)
COPY backend/package*.json ./
# Prefer npm ci if lockfile exists; fallback to npm install
RUN npm install

# App files
COPY forecaster.pkl .
COPY utility_consumption_features.csv .
COPY backend/server.js .
COPY backend/predict.py .
COPY frontend ./frontend

EXPOSE 8000
CMD ["node", "server.js"]