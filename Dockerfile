FROM python:3.12-slim

WORKDIR /app

# System dependencies: ffmpeg decodes uploads (.wav, browser .webm/.ogg/.m4a) to PCM WAV
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create necessary directories
RUN mkdir -p temp plots reports data

# Expose port 7860 (Hugging Face Spaces default)
EXPOSE 7860

# Set environment variables
ENV FLASK_APP=app.py
ENV PORT=7860

# Run the Flask app with Gunicorn (matches the Procfile's WSGI server).
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--timeout", "120", "app:app"]
