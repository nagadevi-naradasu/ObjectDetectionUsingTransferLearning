# Build stage
FROM python:3.9-slim-bookworm AS builder

WORKDIR /build

# Install system dependencies with retry logic
RUN apt-get update --fix-missing && \
    for i in 1 2 3; do apt-get install -y build-essential && break || sleep 5; done && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Final stage
FROM python:3.9-slim-bookworm

WORKDIR /app

# Install runtime system dependencies for OpenCV and YOLO with retry logic
RUN apt-get update --fix-missing && \
    for i in 1 2 3; do apt-get install -y libgl1-mesa-glx libglib2.0-0 && break || sleep 5; done && \
    rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY api.py .
COPY config.yaml .
# Note: In a production CD pipeline, the model weights would be injected here.
# For this task, we assume the weights are generated and exist in the context or fallback to pretrained.
COPY runs/detect/custom_object_detection/experiment_1/weights/best.p[t] ./weights/best.pt

# Ensure weights directory exists
RUN mkdir -p weights

EXPOSE 8000

# Set environment variables
ENV MODEL_PATH=/app/weights/best.pt

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
