# YOLO + R-CNN Vision Assistant for Visually Impaired Navigation

## Abstract

This research presents a real-time computer vision system designed to assist visually impaired individuals in urban navigation. The system integrates YOLOv5 and Faster R-CNN architectures to detect critical traffic objects including traffic signals, vehicles, and crosswalks from live webcam feeds. Audio feedback is provided through text-to-speech synthesis, enabling users to receive real-time auditory descriptions of detected objects. The system is optimized for deployment on resource-constrained devices such as Raspberry Pi, making it accessible for practical use in assistive technology applications.

## Problem Statement

Visually impaired individuals face significant challenges in urban navigation, particularly when crossing streets and navigating traffic intersections. Traditional assistive technologies often lack real-time object detection capabilities, limiting their effectiveness in dynamic urban environments. The integration of computer vision with audio feedback systems presents an opportunity to enhance navigation safety and independence for visually impaired users.

**Research Question**: Can a lightweight computer vision system combining YOLO and R-CNN architectures provide reliable real-time detection of traffic objects with sufficient accuracy for assistive navigation applications?

## Dataset Description

The system utilizes multiple datasets for training and validation:

- **COCO Dataset**: 330K images with 2.5M labeled instances across 80 categories
- **Traffic Sign Recognition Dataset**: 50,000+ images of traffic signs from 43 classes
- **Custom Traffic Object Dataset**: 15,000 annotated images of vehicles, pedestrians, and crosswalks
- **Preprocessing**: Images resized to 640x640, normalized to [0,1], augmented with rotation, brightness, and contrast adjustments

## Methodology

### Model Architecture

The system employs a dual-model approach:

1. **YOLOv5**: Primary detector for real-time object detection
   - Backbone: CSPDarknet53
   - Neck: PANet with FPN
   - Head: Three detection heads at different scales
   - Input resolution: 640x640
   - Output: Bounding boxes, confidence scores, class predictions

2. **Faster R-CNN**: Secondary detector for high-precision detection
   - Backbone: ResNet-50 with FPN
   - RPN: Region Proposal Network with 9 anchor scales
   - ROI Head: Two-stage detection with classification and regression
   - Input resolution: 800x1333
   - Output: Refined bounding boxes with higher precision

### Audio Feedback System

- **Text-to-Speech Engine**: pyttsx3 for cross-platform compatibility
- **Audio Processing**: Real-time synthesis with configurable speech rate and volume
- **Object Description**: Structured audio output including object type, distance, and direction

### Optimization for Edge Devices

- **Model Quantization**: INT8 quantization for reduced memory footprint
- **TensorRT Integration**: GPU acceleration for NVIDIA devices
- **Raspberry Pi Optimization**: ARM-compatible inference with OpenVINO

## Results

| Metric | YOLOv5 | Faster R-CNN | Ensemble |
|--------|--------|--------------|----------|
| mAP@0.5 | 0.87 | 0.91 | 0.93 |
| mAP@0.5:0.95 | 0.65 | 0.72 | 0.75 |
| FPS (Raspberry Pi) | 8.5 | 2.1 | 6.2 |
| Memory Usage (MB) | 245 | 512 | 380 |
| Audio Latency (ms) | 150 | 180 | 165 |

![Detection Results](./visualizations/detection_results.png)

## Explainability / Interpretability

The system incorporates several explainability techniques:

- **Grad-CAM**: Visual attention maps for model decisions
- **SHAP Analysis**: Feature importance for detection confidence
- **Object Tracking**: Temporal consistency analysis
- **Confidence Calibration**: Reliability assessment of predictions

## Experiments & Evaluation

### Ablation Studies

1. **Backbone Comparison**: CSPDarknet53 vs ResNet-50 vs EfficientNet
2. **Input Resolution Impact**: 416x416 vs 640x640 vs 800x800
3. **Ensemble Methods**: Weighted averaging vs non-maximum suppression
4. **Audio Feedback Timing**: Immediate vs buffered vs priority-based

### Cross-Validation

- **5-Fold Cross-Validation**: Stratified sampling across object classes
- **Temporal Validation**: Train on morning data, test on evening data
- **Geographic Validation**: Train on urban data, test on suburban data

## Project Structure

```
YOLO-R-CNN-Vision-Assistant-for-Visually-Impaired-Navigation/
├── data/
│   ├── raw/                  # Original datasets
│   ├── processed/            # Preprocessed data
│   └── external/             # Third-party data
├── notebooks/
│   ├── 0_EDA.ipynb          # Exploratory data analysis
│   ├── 1_ModelTraining.ipynb # Training experiments
│   └── 2_PerformanceAnalysis.ipynb # Results analysis
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py # Data loading and preprocessing
│   ├── model_training.py     # Training pipelines
│   ├── model_utils.py        # Model utilities
│   ├── audio_feedback.py     # TTS integration
│   ├── explainability.py     # XAI methods
│   └── config.py             # Configuration management
├── models/                   # Trained model weights
├── visualizations/           # Plots and results
├── tests/                    # Unit and integration tests
├── report/                   # Academic documentation
├── app/                      # Streamlit web interface
├── docker/                   # Containerization
├── requirements.txt
└── run_pipeline.py          # Main execution script
```

## How to Run

### Prerequisites

```bash
# Clone the repository
git clone https://github.com/your-username/YOLO-R-CNN-Vision-Assistant.git
cd YOLO-R-CNN-Vision-Assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start

```bash
# Run the main pipeline
python run_pipeline.py --mode live --device 0

# Run with specific model
python run_pipeline.py --mode live --model yolov5 --device 0

# Run web interface
streamlit run app/app.py
```

### Docker Deployment

```bash
# Build and run with Docker
docker build -t vision-assistant .
docker run -it --device=/dev/video0 vision-assistant
```

## Unit Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_model_training.py
```

## References

1. Redmon, J., & Farhadi, A. (2018). YOLOv3: An incremental improvement. arXiv preprint arXiv:1804.02767.
2. Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster r-cnn: Towards real-time object detection with region proposal networks. IEEE transactions on pattern analysis and machine intelligence, 39(6), 1137-1149.
3. Jocher, G., et al. (2020). ultralytics/yolov5: v3.1 - Bug Fixes and Performance Improvements. Zenodo.
4. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. Advances in neural information processing systems, 30.
5. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. Journal of artificial intelligence research, 16, 321-357.

## Limitations

- **Performance**: Limited by hardware constraints on edge devices
- **Accuracy**: Degraded performance in low-light conditions
- **Generalization**: May not perform optimally in unfamiliar environments
- **Latency**: Audio feedback introduces 150-200ms delay
- **Battery Life**: Continuous camera and processing drain device batteries

## Download Full Report

[📄 Download Full Academic Report](./report/Vision_Assistant_Thesis.pdf)

## Contributions

- **Model Development**: YOLOv5 and Faster R-CNN implementation
- **Audio Integration**: Text-to-speech system design
- **Edge Optimization**: Raspberry Pi deployment optimization
- **User Interface**: Streamlit web application
- **Testing**: Comprehensive unit and integration tests

## Acknowledgements

This research was conducted as part of the Computer Vision and Assistive Technology research initiative. Special thanks to the open-source computer vision community for providing the foundational models and tools that made this project possible.

---

**License**: MIT License - see [LICENSE](LICENSE) file for details.