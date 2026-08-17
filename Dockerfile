# BTC Direction Trader - Multi-stage Docker build
# Build stage
FROM python:3.11-slim AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml README.md ./

# Install dependencies in a virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -e .

# Runtime stage
FROM python:3.11-slim AS runtime

# Install runtime dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r trader && useradd -r -g trader -d /app -s /bin/bash trader

# Set working directory
WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY src/ ./src/
COPY config.yaml ./
COPY scripts/ ./scripts/

# Create directories for data, models, logs
RUN mkdir -p /app/data /app/models /app/logs && \
    chown -R trader:trader /app

# Switch to non-root user
USER trader

# Health check - verifies the trading loop is running and making progress
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "
import json, os, time
health_file = 'logs/health_check.json'
if not os.path.exists(health_file):
    print('FAIL: health check file not found')
    exit(1)
try:
    with open(health_file) as f:
        data = json.load(f)
    age = time.time() - time.mktime(time.strptime(data['timestamp'][:19], '%Y-%m-%dT%H:%M:%S'))
    max_age = 600
    if age > max_age:
        print(f'FAIL: health check stale (age={age:.0f}s > {max_age}s)')
        exit(1)
    print(f'OK: cycle={data[\"cycle\"]} age={age:.0f}s status={data[\"status\"]}')
except Exception as e:
    print(f'FAIL: {e}')
    exit(1)
" || exit 1

# Default command - run trading loop in dry-run mode for safety
ENTRYPOINT ["btc-trader"]
CMD ["--dry-run", "--once"]