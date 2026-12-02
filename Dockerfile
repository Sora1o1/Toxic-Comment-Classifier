# Multi-stage Docker build for Toxic Comment Classifier
# Stage 1: Base image with dependencies
FROM python:3.10-slim as base

LABEL maintainer="your.email@example.com"
LABEL description="Toxic Comment Classifier - Production API"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('omw-1.4')"

# Stage 2: Application
FROM base as application

# Copy application code
COPY src/ /app/src/
COPY api/ /app/api/
COPY configs/ /app/configs/
COPY setup.py /app/

# Install the package
RUN pip install -e .

# Create directories for models and data
RUN mkdir -p /app/models_saved /app/data /app/mlruns

# Expose ports
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Run the API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
