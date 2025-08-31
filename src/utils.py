from typing import Dict
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def plot_history(history, out_path: str):
    hist = history.history
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.plot(hist['accuracy'], label='train_acc')
    ax.plot(hist['val_accuracy'], label='val_acc')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, labels, out_path: str):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)