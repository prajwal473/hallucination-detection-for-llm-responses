# Minimal Dockerfile for Hugging Face Spaces / Containerized Streamlit deployment
FROM python:3.11-slim

# Prevent Python from buffering stdout/stderr and writing .pyc files
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install minimal build tools for binary wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy minimal deployment requirements first for optimal layer caching
COPY requirements.txt .

# Install dependencies with PyTorch CPU
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code and configurations
COPY . .

# Set up non-root user (standard UID 1000 for Hugging Face Spaces)
RUN useradd -m -u 1000 user && \
    chown -R user:user /app
USER user

# Expose standard Hugging Face Spaces port (7860)
EXPOSE 7860

# Healthcheck to verify app responsiveness
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:7860/_stcore/health || exit 1

# Launch Streamlit web application
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
