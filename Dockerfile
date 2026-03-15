FROM python:3.11-slim

# Install system dependencies for FAISS / torch
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install dependencies (layer cache friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('stopwords', quiet=True)"

# Copy source
COPY . .

# Create directories
RUN mkdir -p logs app/models/saved

# Expose API port
EXPOSE 8000

# Default: start FastAPI
CMD ["python", "main.py", "--api"]
