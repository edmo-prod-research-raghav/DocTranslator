# Use an official lightweight Python image
FROM python:3.11-slim

# Set environment variables to prevent Python from writing pyc files and buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies
# libreoffice is required for the V2 DOCX-to-PDF conversion pipeline
RUN apt-get update && apt-get install -y --no-install-recommends \
    libreoffice-core \
    libreoffice-writer \
    fonts-liberation \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user for security (privileges are dropped further down,
# AFTER dependencies are installed as root)
RUN useradd -m -s /bin/bash appuser

# Create and set the working directory
WORKDIR /app

# Install Python dependencies AS ROOT into the system site-packages. Doing this
# before switching users keeps the install clean (no --user fallback) and puts
# uvicorn on the normal PATH.
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Create the runtime data directories and hand /app to the non-root user. The
# app writes docflow.db and rendered results here; creating storage/ (and a
# data/ dir for the DB) in the image with appuser ownership also means a named
# volume mounted over them inherits that ownership instead of defaulting to root.
RUN mkdir -p /app/storage /app/data && chown -R appuser:appuser /app

# Drop privileges for runtime
USER appuser

# Healthcheck so orchestration systems know when the app is ready. The start
# period is generous because the first import loads heavy modules (PyMuPDF,
# numpy, lingua) on a cold container.
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl --fail http://localhost:8000/api/v1/health || exit 1

# Expose the port FastAPI runs on
EXPOSE 8000

# Run the FastAPI application using Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
