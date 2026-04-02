# Crash Detection System

A deep learning pipeline for detecting vehicle crashes in video footage using a fine-tuned DenseNet121 classifier. The system processes video frame-by-frame, classifying each frame as `crash` or `no_crash` with a confidence score, and outputs an annotated video.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [What The Platform Does](#2-what-the-platform-does)
3. [System Overview](#3-system-overview)
4. [System Architecture](#4-system-architecture)
5. [Code Structure & Reproducibility](#5-code-structure--reproducibility)
6. [Core Logic Deep Dive](#6-core-logic-deep-dive)
7. [Architecture Decisions](#7-architecture-decisions)
8. [Performance Optimizations](#8-performance-optimizations)
9. [Setup Instructions](#9-setup-instructions)
10. [API Reference](#10-api-reference)
11. [Known Limitations](#11-known-limitations)
12. [What I'd Improve With More Time](#12-what-id-improve-with-more-time)

---

## 1. Problem Statement

Road traffic crashes are a leading cause of injury and death worldwide. Automated crash detection from video feeds — dashcams, traffic cameras, surveillance systems — can dramatically reduce emergency response times by alerting authorities the moment an incident occurs, without relying on bystander reports.

The core challenge is distinguishing crash frames from normal driving footage reliably and in near real-time. This requires:

- A model that generalizes across diverse crash types, lighting conditions, and camera angles
- A preprocessing pipeline that normalizes raw video frames into a consistent format
- An inference engine that can annotate and output video without significant latency

This project addresses all three by building a complete end-to-end pipeline: from raw labeled image folders → trained model → annotated output video.

---

## 2. What The Platform Does

The platform provides three core capabilities:

**Training** — Given a labeled dataset of crash and no-crash images organized in `train/` and `val/` subdirectories, it fine-tunes a pretrained DenseNet121 model and saves the best-performing weights.

**Inference** — Given any video file and a trained model checkpoint, it runs frame-by-frame classification, overlays the prediction label and confidence score on each frame, and writes an annotated output video.

**Testing** — A self-contained test suite that synthetically generates dummy data, runs the full pipeline (data loading → training → saving → inference), and validates outputs end-to-end.

```
Input Video ──► Frame Extraction ──► Preprocessing ──► DenseNet121 ──► Label + Confidence
                                                                              │
                                                                              ▼
                                                                     Annotated Output Video
```

---

## 3. System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Crash Detection System                       │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌───────────────────────┐  │
│  │   Dataset    │    │    Model     │    │      Inference        │  │
│  │  (dataset.py)│    │  (model.py)  │    │   (inference.py)      │  │
│  │              │    │              │    │                       │  │
│  │ ImageFolder  │    │ DenseNet121  │    │  OpenCV VideoCapture  │  │
│  │ Augmentation │───►│ + Custom     │───►│  Frame-by-frame       │  │
│  │ Normalization│    │   Classifier │    │  Softmax + Annotate   │  │
│  └──────────────┘    └──────────────┘    └───────────────────────┘  │
│          │                  ▲                                        │
│          │                  │                                        │
│          ▼                  │                                        │
│  ┌──────────────────────────┴──────────────────────────────────┐    │
│  │                       train.py                              │    │
│  │   Training Loop  ──►  Validation  ──►  Best Model Save      │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

The system is split into four focused modules:

| Module | Responsibility |
|---|---|
| `dataset.py` | Data loading, augmentation, normalization |
| `model.py` | DenseNet121 architecture with custom head |
| `train.py` | Training loop, validation, checkpointing |
| `inference.py` | Video I/O, frame preprocessing, annotation |

---

## 4. System Architecture

### Model Architecture

The backbone is DenseNet121 pretrained on ImageNet. The final fully-connected classifier layer is replaced with a new linear layer sized to the number of target classes (default: 2).

```
Input Image (224×224×3)
        │
        ▼
┌───────────────────────────────────────────┐
│              DenseNet121 Backbone          │
│                                           │
│  Conv2d(7×7, stride=2)                    │
│        │                                  │
│        ▼                                  │
│  MaxPool(3×3, stride=2)                   │
│        │                                  │
│        ▼                                  │
│  ┌─────────────┐                          │
│  │ Dense Block │  (6 layers)              │
│  └──────┬──────┘                          │
│         │ Transition Layer                │
│  ┌─────────────┐                          │
│  │ Dense Block │  (12 layers)             │
│  └──────┬──────┘                          │
│         │ Transition Layer                │
│  ┌─────────────┐                          │
│  │ Dense Block │  (24 layers)             │
│  └──────┬──────┘                          │
│         │ Transition Layer                │
│  ┌─────────────┐                          │
│  │ Dense Block │  (16 layers)             │
│  └──────┬──────┘                          │
│         │                                 │
│  Global Average Pooling                   │
│         │                                 │
│  Feature Vector (1024-dim)                │
└──────────────────┬────────────────────────┘
                   │  [Frozen when feature_extract=True]
                   ▼
        ┌──────────────────┐
        │  Linear(1024, 2) │  ◄── Custom classifier head (trainable)
        └──────────────────┘
                   │
                   ▼
        Logits [crash, no_crash]
                   │
                   ▼
              Softmax
                   │
                   ▼
        Predicted Class + Confidence
```

### Dense Block Detail

Each Dense Block connects every layer to every subsequent layer, enabling feature reuse and mitigating vanishing gradients:

```
  x₀ ──────────────────────────────────────────► concat
   │                                                │
   └──► BN → ReLU → Conv ──► x₁ ─────────────► concat
                               │                   │
                               └──► BN → ReLU → Conv ──► x₂
```

### Training Data Flow

```
data/
├── train/
│   ├── crash/        ──► Augmented: Flip, Rotate±10°, ColorJitter
│   └── no_crash/     ──► Augmented: Flip, Rotate±10°, ColorJitter
└── val/
    ├── crash/        ──► No augmentation (resize + normalize only)
    └── no_crash/
```

### Inference Data Flow

```
video.mp4
    │
    ▼
OpenCV VideoCapture
    │
    ├── frame (BGR numpy array)
    │       │
    │       ▼
    │   BGR → RGB → PIL Image
    │       │
    │       ▼
    │   Resize(224×224) → ToTensor → Normalize(ImageNet stats)
    │       │
    │       ▼
    │   unsqueeze(0) → [1, 3, 224, 224] tensor
    │       │
    │       ▼
    │   model(tensor) → logits
    │       │
    │       ▼
    │   softmax → (class, confidence)
    │       │
    │       ▼
    │   cv2.putText overlay (RED=crash, GREEN=no_crash)
    │       │
    │       ▼
    │   VideoWriter.write(annotated_frame)
    │
    └── (repeat for all frames)
            │
            ▼
       output.mp4
```

---

## 5. Code Structure & Reproducibility

```
.
├── src/
│   ├── dataset.py       # DataLoader factory with augmentation pipelines
│   ├── model.py         # CrashDetectionModel (DenseNet121 + custom head)
│   ├── train.py         # Training loop + CLI entry point
│   └── inference.py     # Video inference + annotation + CLI entry point
├── tests/
│   └── test_pipeline.py # End-to-end integration test
├── requirements.txt     # Python dependencies
└── README.md
```

### Expected Data Directory Structure

```
data/
├── train/
│   ├── crash/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── no_crash/
│       ├── img001.jpg
│       └── ...
└── val/
    ├── crash/
    │   └── ...
    └── no_crash/
        └── ...
```

The dataset module uses `torchvision.datasets.ImageFolder`, which automatically infers class labels from subdirectory names in alphabetical order. This means class index `0 = crash`, `1 = no_crash` — matching the hardcoded `class_names` list in `inference.py`.

### Reproducibility Notes

- ImageNet normalization stats (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) are applied consistently across training and inference.
- The best model weights (highest validation accuracy) are saved via `copy.deepcopy(model.state_dict())` and restored at the end of training — ensuring the saved checkpoint is always the best epoch, not the last.
- `DataLoader` uses `shuffle=True` for both train and val splits. For strict reproducibility, set `torch.manual_seed()` before training.

---

## 6. Core Logic Deep Dive

### Data Augmentation (`dataset.py`)

Training applies stochastic augmentations to improve generalization:

```python
transforms.RandomHorizontalFlip()           # mirrors left/right driving scenarios
transforms.RandomRotation(10)               # handles tilted camera angles
transforms.ColorJitter(                     # simulates lighting variation
    brightness=0.2, contrast=0.2,
    saturation=0.2, hue=0.1
)
transforms.Normalize(                       # aligns with ImageNet pretrain distribution
    [0.485, 0.456, 0.406],
    [0.229, 0.224, 0.225]
)
```

Validation uses only resize + normalize — no augmentation — to get an unbiased accuracy estimate.

### Feature Extraction vs Fine-Tuning (`model.py`)

When `feature_extract=True` (default), all DenseNet backbone parameters are frozen:

```python
for param in self.model.parameters():
    param.requires_grad = False
```

Only the new classifier head (`Linear(1024, num_classes)`) is trainable. This is reflected in the optimizer, which targets only classifier parameters:

```python
optimizer = optim.Adam(model.model.classifier.parameters(), lr=args.lr)
```

This approach is faster and less prone to overfitting on small datasets, since the backbone already encodes rich visual features from ImageNet.

### Training Loop (`train.py`)

The loop follows the standard PyTorch train/eval phase pattern:

```
for each epoch:
    for phase in [train, val]:
        set model.train() or model.eval()
        for each batch:
            forward pass
            compute CrossEntropyLoss
            if train: backward + optimizer.step()
            accumulate loss and correct predictions
        compute epoch_loss and epoch_acc
        if val and epoch_acc > best_acc:
            deep copy model weights
```

```
Epoch N
├── Train Phase
│   ├── model.train()  → enables dropout, batchnorm in train mode
│   ├── zero_grad()
│   ├── forward()
│   ├── loss.backward()
│   └── optimizer.step()
└── Val Phase
    ├── model.eval()   → disables dropout, batchnorm uses running stats
    ├── torch.no_grad() context (implicit via set_grad_enabled)
    └── track best accuracy → save weights
```

### Inference Engine (`inference.py`)

Frame-level classification with confidence-based color coding:

```python
probabilities = torch.nn.functional.softmax(outputs, dim=1)
prob, preds = torch.max(probabilities, 1)

color = (0, 0, 255) if prediction == 'crash' else (0, 255, 0)  # RED or GREEN
label = f"{prediction}: {confidence:.2f}"
cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
```

The softmax converts raw logits to a probability distribution. `torch.max` returns the highest probability class and its confidence score, which is displayed on the frame.

---

## 7. Architecture Decisions

### Why DenseNet121?

| Property | Benefit for this task |
|---|---|
| Dense connectivity | Strong feature reuse — useful when crash visual cues are subtle |
| Fewer parameters than ResNet | Less overfitting risk on limited crash datasets |
| Pretrained on ImageNet | Transfers low-level edge/texture features directly applicable to crash detection |
| 1024-dim feature vector | Rich representation before the classification head |

Alternatives considered:

- **ResNet50** — more parameters, similar accuracy, less efficient feature reuse
- **EfficientNet** — better accuracy/compute tradeoff but more complex to fine-tune
- **MobileNet** — faster inference but lower accuracy ceiling

### Why Feature Extraction (Frozen Backbone)?

Crash detection datasets are typically small. Fine-tuning all layers on a small dataset risks catastrophic forgetting of ImageNet features and overfitting. Freezing the backbone and training only the head is a well-established strategy for small-data transfer learning.

### Why CrossEntropyLoss?

Binary classification with two mutually exclusive classes. CrossEntropyLoss combines `LogSoftmax + NLLLoss` internally, making it numerically stable and the standard choice for multi-class classification.

### Why Adam Optimizer?

Adam adapts learning rates per parameter, converges faster than SGD on most vision fine-tuning tasks, and requires less hyperparameter tuning. With a frozen backbone, only the classifier head parameters are updated, making Adam's adaptive behavior especially effective.

### Why Frame-Level Classification?

The simplest viable approach. Each frame is classified independently without temporal context. This avoids the complexity of sequence models (LSTMs, transformers) while still being effective for crash detection, since crash frames contain strong visual signals (deformation, debris, unusual angles).

---

## 8. Performance Optimizations

### Training

- `num_workers=4` in DataLoader enables parallel data loading, preventing the GPU from starving while waiting for CPU preprocessing.
- `torch.set_grad_enabled(phase == 'train')` disables gradient computation during validation, reducing memory usage and speeding up the val pass.
- `copy.deepcopy(model.state_dict())` only triggers on validation accuracy improvement, avoiding unnecessary memory copies every epoch.

### Inference

- `model.eval()` disables dropout and switches BatchNorm to use running statistics — both faster and deterministic.
- `torch.no_grad()` context during inference eliminates autograd overhead.
- Frames are processed one at a time (batch size 1). For higher throughput, frames could be batched before inference.

### Memory

- The frozen backbone means only the classifier head gradients are stored during training, significantly reducing GPU memory usage.
- `input_tensor.unsqueeze(0)` adds the batch dimension in-place without copying data.

---

## 9. Setup Instructions

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional but recommended for training)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd crash-detection

# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Prepare Your Dataset

Organize your labeled images into the following structure:

```
data/
├── train/
│   ├── crash/       ← crash frame images (.jpg, .png)
│   └── no_crash/    ← normal driving frame images
└── val/
    ├── crash/
    └── no_crash/
```

### Train

```bash
cd src
python train.py --data_dir ../data --epochs 25 --batch_size 32 --lr 0.001 --save_path best_model.pth
```

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `../data` | Path to dataset root |
| `--epochs` | `25` | Number of training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `0.001` | Adam learning rate |
| `--save_path` | `best_model.pth` | Output path for best model weights |

### Run Inference

```bash
cd src
python inference.py --video path/to/video.mp4 --model best_model.pth --output output.mp4
```

| Argument | Default | Description |
|---|---|---|
| `--video` | required | Path to input video file |
| `--model` | `best_model.pth` | Path to trained model weights |
| `--output` | `output.mp4` | Path for annotated output video |

### Run Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

---

## 10. API Reference

### `get_dataloaders(data_dir, batch_size=32, input_size=224)`

**Module:** `src/dataset.py`

Creates train and validation DataLoaders from an ImageFolder-structured directory.

**Parameters:**

| Name | Type | Default | Description |
|---|---|---|---|
| `data_dir` | `str` | — | Root directory containing `train/` and `val/` subdirs |
| `batch_size` | `int` | `32` | Number of samples per batch |
| `input_size` | `int` | `224` | Image resize target (height and width) |

**Returns:** `(dataloaders, dataset_sizes, class_names)`

| Name | Type | Description |
|---|---|---|
| `dataloaders` | `dict` | `{'train': DataLoader, 'val': DataLoader}` |
| `dataset_sizes` | `dict` | `{'train': int, 'val': int}` |
| `class_names` | `list[str]` | Alphabetically ordered class labels |

---

### `CrashDetectionModel(num_classes=2, feature_extract=True)`

**Module:** `src/model.py`

DenseNet121-based binary classifier.

**Parameters:**

| Name | Type | Default | Description |
|---|---|---|---|
| `num_classes` | `int` | `2` | Number of output classes |
| `feature_extract` | `bool` | `True` | If `True`, freezes all backbone parameters |

**Methods:**

- `forward(x)` — Takes a `[B, 3, H, W]` tensor, returns logits `[B, num_classes]`

---

### `train_model(model, dataloaders, dataset_sizes, criterion, optimizer, num_epochs=25, device='cpu')`

**Module:** `src/train.py`

Runs the training loop and returns the model loaded with best validation weights.

**Parameters:**

| Name | Type | Description |
|---|---|---|
| `model` | `nn.Module` | Model to train |
| `dataloaders` | `dict` | Output of `get_dataloaders` |
| `dataset_sizes` | `dict` | Output of `get_dataloaders` |
| `criterion` | `nn.Module` | Loss function (e.g. `CrossEntropyLoss`) |
| `optimizer` | `Optimizer` | Optimizer instance |
| `num_epochs` | `int` | Number of epochs (default `25`) |
| `device` | `str` | `'cpu'` or `'cuda:0'` |

**Returns:** `nn.Module` — Model with best validation accuracy weights loaded

---

### `predict_video(video_path, model_path, output_path='output.mp4', input_size=224)`

**Module:** `src/inference.py`

Runs frame-by-frame inference on a video and writes an annotated output.

**Parameters:**

| Name | Type | Default | Description |
|---|---|---|---|
| `video_path` | `str` | — | Path to input video |
| `model_path` | `str` | — | Path to `.pth` model weights file |
| `output_path` | `str` | `'output.mp4'` | Path for annotated output video |
| `input_size` | `int` | `224` | Frame resize target |

**Output:** Annotated `.mp4` video with per-frame label and confidence overlay.

- 🔴 Red label = `crash` detected
- 🟢 Green label = `no_crash`

---

## 11. Known Limitations

**Frame-level classification has no temporal context**
Each frame is classified independently. A crash that unfolds over multiple frames may produce inconsistent predictions (e.g., alternating crash/no_crash) because the model has no memory of previous frames.

**Class label order is hardcoded**
`inference.py` hardcodes `class_names = ['crash', 'no_crash']`. If the dataset directory structure produces a different alphabetical ordering, predictions will be inverted. This must match the order used during training.

**No class imbalance handling**
Real-world crash datasets are heavily imbalanced (far more normal driving than crash footage). The current pipeline uses no weighted sampling or loss weighting, which can bias the model toward the majority class.

**Single-label binary classification only**
The model outputs one label per frame. It cannot detect multiple events simultaneously or localize where in the frame the crash occurs (no bounding boxes or segmentation).

**Inference is sequential (batch size 1)**
Frames are processed one at a time. This is simple but not optimal for throughput on GPU hardware.

**No confidence threshold filtering**
All predictions are displayed regardless of confidence. Low-confidence predictions (e.g., 0.51) are treated the same as high-confidence ones (e.g., 0.99).

---

## 12. What I'd Improve With More Time

**Temporal modeling**
Replace or augment frame-level classification with a sequence model. A sliding window of frames fed into an LSTM or a 3D CNN (e.g., SlowFast, VideoSwin) would capture the motion dynamics that distinguish a crash from a near-miss.

**Confidence thresholding**
Add a configurable confidence threshold. Frames below the threshold would be labeled `uncertain` rather than forcing a binary prediction, reducing false positives.

**Weighted loss / oversampling**
Address class imbalance with `torch.utils.data.WeightedRandomSampler` or by passing class weights to `CrossEntropyLoss`. This would improve recall on the minority crash class.

**Full fine-tuning with learning rate scheduling**
After initial feature extraction training, unfreeze the backbone and fine-tune end-to-end with a lower learning rate and a cosine annealing or step decay scheduler. This typically yields a few percentage points of accuracy improvement.

**Batch inference**
Buffer multiple frames and run inference in batches to maximize GPU utilization during video processing.

**Model export to ONNX / TorchScript**
Export the trained model for deployment in production environments (edge devices, C++ runtimes) without a Python dependency.

**Grad-CAM visualization**
Integrate Gradient-weighted Class Activation Mapping to visualize which regions of the frame the model focuses on. This aids debugging and builds trust in model predictions.

**Automated class name detection**
Instead of hardcoding `class_names` in `inference.py`, save the class mapping alongside the model weights at training time (e.g., in a JSON sidecar file) and load it automatically during inference.

**Experiment tracking**
Integrate MLflow or Weights & Biases to log hyperparameters, metrics, and artifacts across training runs, enabling systematic comparison and reproducibility.
