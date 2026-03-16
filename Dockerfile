FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies (for PyMuPDF)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create required directories
RUN mkdir -p data/generated/outputs data/generated/cache

# Expose port (Railway/Render/Fly set $PORT at runtime)
EXPOSE 8000

# Start server — uses $PORT env var if set, otherwise 8000
CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
