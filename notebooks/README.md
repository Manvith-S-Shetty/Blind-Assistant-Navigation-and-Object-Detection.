# Jupyter Notebooks

This directory contains Jupyter notebooks for exploratory data analysis, model training, and performance analysis.

## Notebooks Overview

### 0_EDA.ipynb
**Exploratory Data Analysis**
- Dataset exploration and visualization
- Class distribution analysis
- Image quality assessment
- Annotation analysis
- Data preprocessing insights

### 1_ModelTraining.ipynb
**Model Training Experiments**
- YOLOv5 training pipeline
- Faster R-CNN training pipeline
- Hyperparameter optimization
- Training visualization
- Model comparison

### 2_PerformanceAnalysis.ipynb
**Performance Analysis**
- Model evaluation metrics
- Confusion matrix analysis
- Precision-Recall curves
- SHAP explainability analysis
- Performance comparison

## Usage

1. **Setup Environment**: Ensure you have the conda environment activated
   ```bash
   conda activate vision-assistant
   ```

2. **Start Jupyter**: Launch Jupyter notebook
   ```bash
   jupyter notebook
   ```

3. **Run Notebooks**: Execute notebooks in order for best results

## Dependencies

All required dependencies are included in the `environment.yml` file. The notebooks assume the project structure is maintained and the `src` directory is accessible.

## Notes

- Notebooks are designed to work with the project's data structure
- Results and visualizations are saved to the `visualizations/` directory
- Model checkpoints are saved to the `models/` directory
- Large datasets should be placed in `data/raw/` directory 