import argparse
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

from .config import Config
from .data import load_datasets
from .utils import ensure_dir, save_confusion_matrix


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', type=str, default=Config.data_dir)
    p.add_argument('--img_height', type=int, default=Config.img_height)
    p.add_argument('--img_width', type=int, default=Config.img_width)
    p.add_argument('--color_mode', type=str, choices=['grayscale', 'rgb'], default=Config.color_mode)
    p.add_argument('--batch_size', type=int, default=Config.batch_size)
    p.add_argument('--val_split', type=float, default=Config.val_split)
    p.add_argument('--test_split', type=float, default=Config.test_split)
    p.add_argument('--seed', type=int, default=Config.seed)
    p.add_argument('--model_path', type=str, required=True)
    p.add_argument('--out_matrix', type=str, default='reports/confusion_matrix.png')
    return p.parse_args()


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    ds_train, ds_val, ds_test, num_classes = load_datasets(
        data_dir=args.data_dir,
        img_height=args.img_height,
        img_width=args.img_width,
        color_mode=args.color_mode,
        batch_size=args.batch_size,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
        augment=False,
    )

    model = tf.keras.models.load_model(args.model_path, compile=True)

    # Gather predictions on test set
    y_true = []
    y_pred = []

    class_names = ds_train.class_names if hasattr(ds_train, 'class_names') else None
    if class_names is None:
        # fallback: build from test set element spec
        class_names = [str(i) for i in range(num_classes)]

    for batch_x, batch_y in ds_test:
        logits = model.predict(batch_x, verbose=0)
        y_true.append(batch_y.numpy())
        y_pred.append(np.argmax(logits, axis=1))

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    print("\nClassification Report (Test):")
    print(classification_report(y_true, y_pred, digits=4))

    ensure_dir('reports')
    # save_confusion_matrix(y_true, y_pred, labels=class_names, out_path=os.path.join('reports', 'confusion_matrix.png'))
    save_confusion_matrix(y_true, y_pred, labels=class_names, out_path=args.out_matrix)

if __name__ == '__main__':
    main()