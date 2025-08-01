# YOLO + R-CNN Vision Assistant Makefile
# Common development and deployment tasks

.PHONY: help install test train run clean docker-build docker-run

# Default target
help:
	@echo "YOLO + R-CNN Vision Assistant - Available Commands:"
	@echo ""
	@echo "Environment Setup:"
	@echo "  install          Install dependencies"
	@echo "  conda-env        Create conda environment"
	@echo "  pip-install      Install pip dependencies"
	@echo ""
	@echo "Development:"
	@echo "  test             Run unit tests"
	@echo "  lint             Run code linting"
	@echo "  format           Format code with black"
	@echo ""
	@echo "Training:"
	@echo "  train            Train models"
	@echo "  preprocess       Preprocess data"
	@echo ""
	@echo "Running:"
	@echo "  run              Run live detection"
	@echo "  streamlit        Run Streamlit web interface"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build     Build Docker image"
	@echo "  docker-run       Run Docker container"
	@echo ""
	@echo "Cleanup:"
	@echo "  clean            Clean temporary files"
	@echo "  clean-models     Remove model files"

# Environment Setup
install: conda-env pip-install

conda-env:
	@echo "Creating conda environment..."
	conda env create -f environment.yml

pip-install:
	@echo "Installing pip dependencies..."
	pip install -r requirements.txt

# Development
test:
	@echo "Running unit tests..."
	python -m pytest tests/ -v --cov=src

lint:
	@echo "Running code linting..."
	flake8 src/ tests/ --max-line-length=100
	black --check src/ tests/

format:
	@echo "Formatting code..."
	black src/ tests/ --line-length=100

# Training
train:
	@echo "Starting model training..."
	python run_pipeline.py --mode train

preprocess:
	@echo "Preprocessing data..."
	python -c "from src.data_preprocessing import main; main()"

# Running
run:
	@echo "Starting live detection..."
	python run_pipeline.py --mode live --device 0

streamlit:
	@echo "Starting Streamlit web interface..."
	streamlit run app/app.py

# Docker
docker-build:
	@echo "Building Docker image..."
	docker build -t vision-assistant -f docker/Dockerfile .

docker-run:
	@echo "Running Docker container..."
	docker run -it --device=/dev/video0 -p 8501:8501 vision-assistant

docker-build-raspberry:
	@echo "Building Raspberry Pi Docker image..."
	docker build -t vision-assistant-raspberry -f docker/Dockerfile --target raspberry-pi .

# Cleanup
clean:
	@echo "Cleaning temporary files..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type f -name "*.log" -delete
	find . -type f -name "*.tmp" -delete

clean-models:
	@echo "Removing model files..."
	rm -rf models/*.pt models/*.pth models/*.onnx models/*.pkl

# Data management
download-models:
	@echo "Downloading pretrained models..."
	@mkdir -p models
	@echo "Note: Download YOLOv5 models manually from ultralytics/yolov5"
	@echo "Note: Download Faster R-CNN models manually from torchvision"

setup-data:
	@echo "Setting up data directories..."
	mkdir -p data/raw data/processed data/external
	mkdir -p models visualizations logs
	touch data/raw/.gitkeep data/processed/.gitkeep data/external/.gitkeep models/.gitkeep

# Performance testing
benchmark:
	@echo "Running performance benchmarks..."
	python -c "from src.model_utils import main; main()"

# Documentation
docs:
	@echo "Generating documentation..."
	@echo "Documentation generation not implemented yet"

# Deployment
deploy:
	@echo "Deploying application..."
	@echo "Deployment not implemented yet"

# Monitoring
monitor:
	@echo "Starting monitoring..."
	@echo "Monitoring not implemented yet"

# Backup
backup:
	@echo "Creating backup..."
	tar -czf backup_$(shell date +%Y%m%d_%H%M%S).tar.gz \
		--exclude='*.pyc' \
		--exclude='__pycache__' \
		--exclude='.git' \
		--exclude='venv' \
		--exclude='env' \
		--exclude='*.log' \
		--exclude='models/*.pt' \
		--exclude='models/*.pth' \
		--exclude='data/raw/*' \
		--exclude='data/processed/*' \
		.

# Quick start
quick-start: install setup-data
	@echo "Quick start completed!"
	@echo "Next steps:"
	@echo "1. Add your data to data/raw/"
	@echo "2. Run 'make preprocess' to prepare data"
	@echo "3. Run 'make train' to train models"
	@echo "4. Run 'make run' to start live detection"
	@echo "5. Run 'make streamlit' for web interface" 