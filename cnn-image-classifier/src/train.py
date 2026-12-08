import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from src.dataset import create_dataloaders
from src.model import CustomCNNClassifier


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Stops training early when validation loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, checkpoint_path: str = "outputs/best_cnn.pt") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), self.checkpoint_path)
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def plot_training_curves(history: Dict[str, List[float]], output_path: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, history["val_loss"], label="Validation Loss", marker="o", markersize=3)
    ax1.set_title("Loss vs. Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train Acc", marker="o", markersize=3)
    ax2.plot(epochs, history["val_acc"], label="Validation Acc", marker="o", markersize=3)
    ax2.set_title("Accuracy vs. Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], output_path: str) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix — CIFAR-10 CNN Classifier")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_on_test(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    class_names: List[str],
    device: torch.device,
    output_dir: str,
) -> Dict:
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(labels.numpy().tolist())

    report_text = classification_report(
        all_targets, all_preds, target_names=class_names, digits=4
    )
    report_dict = classification_report(
        all_targets, all_preds, target_names=class_names, output_dict=True
    )
    cm = confusion_matrix(all_targets, all_preds)

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT (TEST SET)")
    print("=" * 60)
    print(report_text)

    print("=" * 60)
    print("CONFUSION MATRIX (ROWS = TRUE, COLS = PREDICTED)")
    print("=" * 60)
    print(cm)

    with open(os.path.join(output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text + "\n\nConfusion Matrix:\n" + np.array2string(cm))

    with open(os.path.join(output_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    plot_confusion_matrix(cm, class_names, os.path.join(output_dir, "confusion_matrix.png"))
    return report_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a custom CNN for image classification.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs (>= 10 recommended)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for DataLoaders")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="L2 weight decay regularization")
    parser.add_argument("--dropout", type=float, default=0.4, help="Dropout rate in classifier head")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience based on val loss")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for checkpoints & reports")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 10:
        print("Warning: Assignment recommends at least 10 epochs; running with", args.epochs)

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=0.1,
        seed=args.seed,
    )

    model = CustomCNNClassifier(num_classes=len(class_names), dropout_rate=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    checkpoint_path = os.path.join(args.output_dir, "best_cnn_model.pt")
    early_stopping = EarlyStopping(patience=args.patience, checkpoint_path=checkpoint_path)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        improved = early_stopping.step(val_loss, model)
        status_mark = " [BEST]" if improved else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}{status_mark}"
        )

        if early_stopping.should_stop:
            print(f"Early stopping triggered at epoch {epoch} (no val loss improvement for {args.patience} epochs).")
            break

    plot_training_curves(history, os.path.join(args.output_dir, "training_curves.png"))
    with open(os.path.join(args.output_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Load best checkpoint before final test evaluation
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    evaluate_on_test(model, test_loader, class_names, device, args.output_dir)
    print(f"\nAll artifacts saved to '{args.output_dir}/'")


if __name__ == "__main__":
    main()
