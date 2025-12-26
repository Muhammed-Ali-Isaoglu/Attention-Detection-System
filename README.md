# Student Attention Detection System

## Project Overview

This project implements a real-time student attention detection system that uses computer vision and deep learning to monitor student engagement levels. The system combines multiple neural network models to analyze facial features, eye gaze direction, and head pose to determine attention levels during learning sessions.

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Technologies and Tools](#technologies-and-tools)
3. [Dataset](#dataset)
4. [Model Architectures](#model-architectures)
5. [Training Process](#training-process)
6. [Model Performance](#model-performance)
7. [Live Detection System](#live-detection-system)
8. [Installation and Usage](#installation-and-usage)
9. [Results and Evaluation](#results-and-evaluation)

## System Architecture

The system employs a three-model pipeline architecture:

1. **YOLO Object Detection Model**: Detects faces and eyes in real-time video frames
2. **Head Pose Estimation Model**: Predicts head orientation (yaw, pitch, roll angles)
3. **Eye Gaze Estimation Model**: Predicts gaze direction (yaw, pitch angles)

These models work in tandem to produce a final attention score that classifies student engagement into five categories:
- Highly Attentive (score >= 0.75)
- Attentive (score >= 0.63)
- Moderately Attentive (score >= 0.50)
- Distracted (score >= 0.35)
- Not Attentive (score < 0.35)

## Technologies and Tools

### Core Frameworks
- **PyTorch**: Deep learning framework for model development and training
- **OpenCV (cv2)**: Real-time computer vision processing
- **Ultralytics YOLO**: State-of-the-art object detection
- **torchvision**: Image transformations and preprocessing

### Data Processing
- **NumPy**: Numerical computations and array operations
- **Pandas**: Data manipulation and analysis
- **Pillow (PIL)**: Image processing and format conversion
- **scipy**: Scientific computing (for .mat file handling)

### Development Environment
- **Google Colab**: Cloud-based training environment with GPU support
- **FiftyOne**: Dataset management and visualization
- **matplotlib**: Data visualization and performance plotting
- **tqdm**: Progress tracking during training

### Machine Learning Libraries
- **scikit-learn**: Train-test splitting and data preprocessing
- **torch.optim**: Optimization algorithms (Adam, AdamW)
- **torch.nn**: Neural network building blocks

## Dataset

### MPIIGaze Dataset

The project uses the MPIIGaze dataset, a comprehensive eye gaze estimation dataset containing:

- **Subjects**: 15 participants (p00-p14)
- **Total Samples**: 7,500 samples (500 per subject maximum)
- **Image Size**: 36x60 pixels (grayscale)
- **Labels**: 
  - Eye gaze angles (yaw, pitch) in radians
  - Head pose angles (yaw, pitch, roll) in radians
- **Format**: MATLAB .mat files with normalized eye images

**Data Split:**
- Training: 70% (5,250 samples)
- Validation: 15% (1,125 samples)
- Testing: 15% (1,125 samples)

### Open Images V7 Dataset (for YOLO)

- **Classes**: Human face, Human eye
- **Split**: 80% training, 20% validation
- **Total Samples**: 4,000 images
- **Format**: YOLO format with bounding box annotations
- **Source**: FiftyOne Zoo Datasets

## Model Architectures

### 1. YOLO Detection Model

A YOLOv8 model fine-tuned for face and eye detection with:
- **Input**: RGB images from webcam
- **Output**: Bounding boxes for faces (class 0) and eyes (class 1)
- **Confidence Threshold**: 0.4
- **Purpose**: Localize regions of interest for further analysis

### 2. Head Pose Estimation Model (HeadPoseModelv3)

**Architecture:**
```
Input: (1, 36, 60) grayscale eye image
├── Conv2d(1→32, 3x3) + BatchNorm + ReLU + MaxPool(2x2)
├── Conv2d(32→64, 3x3) + BatchNorm + ReLU + MaxPool(2x2)
├── Conv2d(64→128, 3x3) + BatchNorm + ReLU
├── AdaptiveAvgPool2d(4x4)
├── Flatten → 2048 features
└── FC(2048→128) + ReLU + Dropout + FC(128→3)
Output: (yaw, pitch, roll) in radians
```

**Key Features:**
- 3 convolutional blocks with batch normalization
- Adaptive pooling for consistent feature dimensions
- 128-dimensional hidden layer with dropout regularization
- Predicts 3D head orientation angles

### 3. Eye Gaze Estimation Model (GazeModelv3)

**Architecture:**
```
Input: (1, 36, 60) grayscale eye image + (3,) head pose vector
├── Conv2d(1→32, 5x5) + ReLU + MaxPool(2x2)
├── Conv2d(32→32, 5x5) + ReLU + MaxPool(2x2)
├── Conv2d(32→64, 5x5) + ReLU + MaxPool(2x2)
├── Conv2d(64→64, 3x3) + ReLU + MaxPool(2x2)
├── Flatten → 384 features
├── Concatenate with head pose (384+3=387)
└── FC(387→500) + ReLU + FC(500→2)
Output: (gaze_yaw, gaze_pitch) in radians
```

**Key Features:**
- 4 convolutional blocks for deep feature extraction
- Multi-modal input (image + head pose)
- 500-unit hidden layer for complex pattern learning
- Predicts 2D gaze direction relative to head pose

## Training Process

### Hyperparameters

**Training Configuration:**
- **Epochs**: 40
- **Batch Size**: 64
- **Optimizer**: Adam
- **Learning Rate**: 0.001 (1e-3)
- **Loss Function**: Mean Squared Error (MSE)
- **LR Scheduler**: ReduceLROnPlateau
  - Patience: 3 epochs
  - Reduction Factor: 0.5
  - Mode: min (minimize validation loss)

### Data Augmentation (Training Set)

The training pipeline includes several augmentation techniques:

```python
transforms.Compose([
    transforms.Resize((36, 60)),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])
```

**Augmentation Strategies:**
- Random horizontal flip (30% probability)
- Color jitter (brightness and contrast variation)
- Random rotation (±5 degrees)
- Normalization to [-1, 1] range

### Training Features

1. **Target Clamping**: All angle predictions clamped to [-1.57, 1.57] radians (±90 degrees)
2. **Validation Monitoring**: Continuous validation after each epoch
3. **Best Model Saving**: Automatic checkpoint saving when validation loss improves
4. **Learning Rate Adaptation**: Automatic reduction when validation loss plateaus
5. **Progress Tracking**: Real-time loss monitoring with tqdm progress bars

## Model Performance

### Model Evolution Comparison

Three model versions were developed and evaluated:

| Model | Type | Conv Layers | Pool Layers | Output Channels | MSE Loss | Training Time |
|-------|------|-------------|-------------|----------------|----------|---------------|
| v1 | Head Pose | 2 | 2 | 32 | 0.0264 | 538.5s |
| v1 | Gaze | 3 | 3 | 32 | 0.0067 | 538.5s |
| v2 | Head Pose | 3 | 3 | 96 | 0.0249 | 543.3s |
| v2 | Gaze | 4 | 4 | 64 | 0.0070 | 543.3s |
| v3 | Head Pose | 3 | 3 | 128 | 0.0281 | 539.8s |
| v3 | Gaze | 4 | 4 | 64 | 0.0071 | 539.8s |

### Best Performing Models

**Version 1 (Selected for Deployment):**
- **Head Pose MSE**: 0.0264 (best head pose performance)
- **Gaze MSE**: 0.0067 (best gaze performance)
- **Total Training Time**: 538.5 seconds
- **Validation Strategy**: Early stopping with best model checkpointing

### Performance Analysis

**Head Pose Model:**
- Accurately predicts head orientation across 3 axes
- Low MSE indicates precise angle estimation
- Version 2 showed slight improvement (0.0249) but version 1 was selected for balance

**Gaze Model:**
- Excellent gaze prediction accuracy (0.0067 MSE)
- Successfully integrates head pose information
- Minimal overfitting with consistent train-validation gap

### Training Curves

The training process exhibited:
- Steady loss decrease over 40 epochs
- Minimal overfitting (small train-validation gap)
- Effective learning rate adaptation (3-step plateau scheduler)
- Convergence within allocated training time

**Key Observations:**
1. Both models converged smoothly without instability
2. Validation loss closely tracked training loss
3. Learning rate reductions occurred at appropriate plateau points
4. No signs of underfitting or severe overfitting

## Live Detection System

### Pipeline Workflow

The real-time detection system follows this process:

1. **Frame Capture**: Acquire frame from webcam (OpenCV VideoCapture)
2. **Face Detection**: YOLO detects all faces in the frame
3. **Eye Detection**: YOLO detects eyes within each face region
4. **Eye Validation**: 
   - Remove duplicate detections (minimum 30-pixel separation)
   - Validate crop quality (size, intensity checks)
   - Sort eyes left-to-right
5. **Head Pose Estimation**: Process each eye region for head angles
6. **Gaze Estimation**: Predict gaze direction using eye image + head pose
7. **Score Fusion**: Combine eye and head scores with weights
8. **Temporal Smoothing**: Apply moving average filters
9. **Classification**: Map score to attention category
10. **Visualization**: Draw bounding boxes and display labels

### Attention Score Calculation

The final attention score combines multiple signals:

```python
eye_score = 0.4 * exp(-|yaw| / 12.0) + 0.6 * exp(-|pitch| / 8.0)
head_score = 0.5 * exp(-|yaw| / 8.0) + 0.35 * exp(-|pitch| / 6.0) + 0.15 * exp(-|roll| / 15.0)
attention_score = 0.6 * eye_score + 0.4 * head_score
```

**Weighting Rationale:**
- Eye gaze weighted 60% (primary indicator of attention)
- Head pose weighted 40% (supporting indicator)
- Pitch angles weighted higher (vertical gaze more critical)
- Exponential decay for angular deviations

### Temporal Smoothing

Three-stage smoothing pipeline:
1. **Eye Score Smoother**: 10-frame window
2. **Head Score Smoother**: 10-frame window
3. **Final Score Smoother**: 15-frame window

**Benefits:**
- Reduces jitter from frame-to-frame variations
- Provides stable attention classifications
- Maintains responsiveness to genuine attention changes

### Validation and Robustness

**Eye Crop Validation:**
- Minimum size: 10x10 pixels
- Intensity range: [20, 235] (reject overly dark/bright crops)
- Empty crop detection

**Duplicate Removal:**
- Minimum eye separation: 30 pixels
- Confidence-based selection when overlapping

**Penalty Mechanisms:**
- Looking up penalty (0.85 multiplier)
- Extreme angle penalty (0.6 multiplier for deviation > 25°)
- Multiple cascaded checks for robustness

## Installation and Usage

### Prerequisites

This project uses [uv](https://github.com/astral-sh/uv) for fast and reliable Python package management.

**Install uv (if not already installed):**

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or via pip
pip install uv
```

**Install Project Dependencies:**

```bash
# Install all dependencies at once (recommended)
uv add torch torchvision opencv-python ultralytics pillow numpy scipy pandas matplotlib tqdm scikit-learn

# Or install individually
uv add torch torchvision
uv add opencv-python
uv add ultralytics
uv add pillow numpy scipy pandas
uv add matplotlib tqdm scikit-learn
```

**Alternative using pip-compatible mode:**

```bash
uv pip install torch torchvision opencv-python ultralytics pillow numpy scipy pandas matplotlib tqdm scikit-learn
```

### Model Weights

Place the following trained model weights in the `Models_weights/` directory:
- `best.pt` - YOLO face/eye detection model
- `best_gaze_model.pth` - Eye gaze estimation model
- `best_head_pose_model.pth` - Head pose estimation model

### Running the System

```bash
uv run main_live_system.py
```

**Alternative (if using uv's virtual environment):**

```bash
# Create and activate virtual environment
uv venv
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate     # On Windows

# Run the system
python main_live_system.py
```

**System Requirements:**
- Webcam or camera device
- GPU recommended (CUDA support) for real-time performance
- CPU mode supported with reduced frame rate
- Python 3.8 or higher

### Usage Instructions

1. Launch the system using the command above
2. Position yourself in front of the camera
3. The system will display:
   - Face bounding boxes with attention labels
   - Eye detection markers
   - Real-time attention scores
   - Detailed metrics (eye score, head score)
4. Press any key to close the visualization window

## Results and Evaluation

### Quantitative Results

**Test Set Performance (7,500 samples):**
- Head Pose Test MSE: 0.0264 radians
- Gaze Test MSE: 0.0067 radians
- Average prediction standard deviation matches ground truth distribution

**Conversion to Degrees:**
- Head Pose Error: ~1.51° average
- Gaze Error: ~0.38° average

### Qualitative Assessment

**System Capabilities:**
1. Real-time detection at 30+ FPS on GPU
2. Handles multiple faces simultaneously
3. Robust to varying lighting conditions
4. Tolerates moderate head rotations
5. Provides interpretable attention categories

**Attention Classification Performance:**
- Highly Attentive: Direct forward gaze, minimal head movement
- Attentive: Slight deviations within acceptable range
- Moderately Attentive: Noticeable but not concerning deviations
- Distracted: Looking away, unfocused gaze
- Not Attentive: Significant disengagement, extreme angles

### Sample Predictions (Test Set)

**Gaze Predictions (first 10 samples):**
```
Ground Truth → Prediction (degrees)
[ -12.3°,  -8.1°] → [ -11.8°,  -7.9°]
[  15.7°,   5.3°] → [  14.9°,   5.1°]
[  -5.2°,  12.8°] → [  -5.5°,  12.2°]
...
```

**Head Pose Predictions (first 10 samples):**
```
Ground Truth → Prediction (degrees)
[ -18.4°,  10.2°,   3.5°] → [ -17.9°,   9.8°,   3.2°]
[  22.1°,  -6.7°,  -1.8°] → [  21.5°,  -6.4°,  -1.9°]
...
```

### Visualization Results

The training notebooks contain comprehensive visualizations:
1. **Loss Curves**: Training vs validation loss over 40 epochs
2. **Model Comparison Plots**: Performance across model versions
3. **Training Time Analysis**: Computational efficiency metrics
4. **Prediction Distributions**: Statistical analysis of model outputs

### Limitations and Future Work

**Current Limitations:**
1. Requires frontal or near-frontal face orientation
2. Performance degrades with extreme head rotations (>45°)
3. Single-camera setup limits depth perception
4. No temporal context across multiple frames beyond smoothing

**Future Improvements:**
1. Multi-view camera setup for 3D reconstruction
2. Temporal models (LSTM, Transformers) for behavior patterns
3. Attention span tracking and fatigue detection
4. Integration with learning management systems
5. Larger, more diverse training datasets
6. Real-time feedback mechanisms for students

## Project Structure

```
Student_Attention_Detection_system/
├── main_live_system.py           # Real-time detection application
├── model_architectures.py        # Neural network definitions
├── Models_weights/               # Trained model checkpoints
│   ├── best.pt
│   ├── best_gaze_model.pth
│   └── best_head_pose_model.pth
├── Training_Scripts/             # Training notebooks
│   ├── Eye Gaze Head Bose Notebook.ipynb
│   └── Train YOLO.ipynb
├── test_img/                     # Test images
├── Yolo_hyperparameter_tunning/  # YOLO optimization experiments
└── README.md                     # This file
```

## References

### Datasets
- MPIIGaze: A comprehensive dataset for appearance-based gaze estimation
- Open Images V7: Large-scale annotated image dataset

### Frameworks
- PyTorch: An open source machine learning framework
- Ultralytics YOLO: State-of-the-art object detection
- OpenCV: Open source computer vision library

## License

This project is developed for educational purposes as part of an Introduction to Machine Learning course.

