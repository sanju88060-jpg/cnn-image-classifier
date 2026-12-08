# Convolutional Neural Network (CNN) for Image Classification

A clean, modular PyTorch image classification project built from scratch on **CIFAR-10** (10 classes, 60,000 color images), featuring on-the-fly data augmentation, 4 convolutional + BatchNorm + ReLU + MaxPool blocks, dropout & weight-decay regularization, validation-loss early stopping, and full evaluation metrics (precision, recall, F1-score, and confusion matrix).

## Project Structure
```text
cnn-image-classifier/
├── src/
│   ├── __init__.py
│   ├── dataset.py     # Data augmentation, normalization & train/val/test DataLoaders
│   ├── model.py       # CustomCNNClassifier built from scratch (4 ConvBlocks + FC head)
│   └── train.py       # Training loop, LR scheduler, early stopping & evaluation reports
├── outputs/           # Saved checkpoints, plots, confusion matrix & classification report
├── requirements.txt
├── .gitignore
└── README.md
```

## Key Engineering & Modeling Choices
1. **Architecture from Scratch (`src/model.py`)**: Uses four `ConvBlock` stages (`Conv2d(3x3, pad=1)` -> `BatchNorm2d` -> `ReLU` -> `MaxPool2d(2x2)`) scaling channels `3 -> 64 -> 128 -> 256 -> 256`, followed by a fully connected classification head (`Flatten` -> `Linear(1024, 512)` -> `BatchNorm1d` -> `ReLU` -> `Dropout` -> `Linear(512, 10)`) with Kaiming/Xavier weight initialization.
2. **Data Augmentation (`src/dataset.py`)**: Applies `RandomHorizontalFlip`, `RandomRotation(15°)`, `RandomAffine` (translation & zoom/scale), and `ColorJitter` strictly to the training split while keeping validation and test transforms clean and deterministic.
3. **Regularization & Early Stopping (`src/train.py`)**: Combines `AdamW` weight decay, `Dropout`, label smoothing (`0.05`), `ReduceLROnPlateau`, and validation-loss `EarlyStopping` that saves the best checkpoint (`best_cnn_model.pt`).
4. **Evaluation (`src/train.py`)**: Computes per-class and macro/weighted **precision**, **recall**, and **F1-score** (`classification_report.txt` & `.json`) alongside a visual **confusion matrix** (`confusion_matrix.png`) and loss/accuracy curves (`training_curves.png`).

## Setup & Execution
```bash
pip install -r requirements.txt
python -m src.train --epochs 20 --batch-size 128 --lr 0.001 --patience 6
```
*(CIFAR-10 downloads automatically on the first run into `data/`.)*
