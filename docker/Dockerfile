# YOLO + R-CNN Vision Assistant Dockerfile
# Multi-stage build for optimized production image

# Base stage with CUDA support (if available)
FROM nvidia/cuda:11.8-devel-ubuntu20.04 as base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PATH="/opt/conda/bin:$PATH"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
    ca-certificates \
    git \
    curl \
    vim \
    build-essential \
    cmake \
    pkg-config \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgthread-2.0-0 \
    libgtk-3-0 \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libatlas-base-dev \
    gfortran \
    libhdf5-dev \
    libhdf5-serial-dev \
    libhdf5-103 \
    libqtgui4 \
    libqtwebkit4 \
    libqt4-test \
    python3-dev \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh \
    && /bin/bash ~/miniconda.sh -b -p /opt/conda \
    && rm ~/miniconda.sh \
    && ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh \
    && echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc \
    && echo "conda activate base" >> ~/.bashrc

# Development stage
FROM base as development

# Create conda environment
COPY environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml

# Activate conda environment
SHELL ["conda", "run", "-n", "vision-assistant", "/bin/bash", "-c"]

# Install additional development dependencies
RUN pip install \
    pytest \
    pytest-cov \
    black \
    flake8 \
    mypy \
    pre-commit

# Set working directory
WORKDIR /app

# Copy source code
COPY . /app/

# Create necessary directories
RUN mkdir -p /app/data/raw /app/data/processed /app/data/external \
    /app/models /app/visualizations /app/logs

# Set permissions
RUN chmod +x /app/run_pipeline.py

# Expose ports
EXPOSE 8501

# Default command
CMD ["conda", "run", "-n", "vision-assistant", "python", "run_pipeline.py", "--mode", "live"]

# Production stage
FROM base as production

# Create conda environment for production
COPY environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml

# Activate conda environment
SHELL ["conda", "run", "-n", "vision-assistant", "/bin/bash", "-c"]

# Set working directory
WORKDIR /app

# Copy only necessary files
COPY src/ /app/src/
COPY app/ /app/app/
COPY run_pipeline.py /app/
COPY requirements.txt /app/
COPY README.md /app/

# Create necessary directories
RUN mkdir -p /app/data/raw /app/data/processed /app/data/external \
    /app/models /app/visualizations /app/logs

# Set permissions
RUN chmod +x /app/run_pipeline.py

# Create non-root user
RUN useradd -m -u 1000 vision_user && \
    chown -R vision_user:vision_user /app

USER vision_user

# Expose ports
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD conda run -n vision-assistant python -c "import cv2; print('Health check passed')" || exit 1

# Default command
CMD ["conda", "run", "-n", "vision-assistant", "python", "run_pipeline.py", "--mode", "live"]

# Raspberry Pi stage
FROM arm64v8/python:3.9-slim as raspberry-pi

# Install system dependencies for ARM
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgthread-2.0-0 \
    libgtk-3-0 \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libatlas-base-dev \
    gfortran \
    libhdf5-dev \
    libhdf5-serial-dev \
    libhdf5-103 \
    libqtgui4 \
    libqtwebkit4 \
    libqt4-test \
    python3-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements for Raspberry Pi (optimized versions)
COPY requirements-raspberry-pi.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ /app/src/
COPY app/ /app/app/
COPY run_pipeline.py /app/
COPY README.md /app/

# Create necessary directories
RUN mkdir -p /app/data/raw /app/data/processed /app/data/external \
    /app/models /app/visualizations /app/logs

# Set permissions
RUN chmod +x /app/run_pipeline.py

# Create non-root user
RUN useradd -m -u 1000 vision_user && \
    chown -R vision_user:vision_user /app

USER vision_user

# Expose ports
EXPOSE 8501

# Default command for Raspberry Pi
CMD ["python", "run_pipeline.py", "--mode", "live", "--model", "yolo"]

# Streamlit stage
FROM base as streamlit

# Create conda environment
COPY environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml

# Activate conda environment
SHELL ["conda", "run", "-n", "vision-assistant", "/bin/bash", "-c"]

# Set working directory
WORKDIR /app

# Copy source code
COPY . /app/

# Create necessary directories
RUN mkdir -p /app/data/raw /app/data/processed /app/data/external \
    /app/models /app/visualizations /app/logs

# Set permissions
RUN chmod +x /app/run_pipeline.py

# Expose Streamlit port
EXPOSE 8501

# Default command for Streamlit
CMD ["conda", "run", "-n", "vision-assistant", "streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"] 