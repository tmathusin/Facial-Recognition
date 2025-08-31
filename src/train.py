import argparse
import os
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from .config import Config
from .data import load_datasets
from .models import build_cnn, build_mobilenetv2
from .utils import ensure_dir, plot_history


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
    p.add_argument('--augment', action='store_true')
    p.add_argument('--arch', type=str, choices=['cnn', 'mobilenetv2'], default=Config.arch)
    p.add_argument('--learning_rate', type=float, default=Config.learning_rate)
    p.add_argument('--epochs', type=int, default=Config.epochs)
    p.add_argument('--model_dir', type=str, default=Config.model_dir)
    p.add_argument('--model_name', type=str, default=Config.model_name)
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
        augment=args.augment,
    )

    input_channels = 1 if args.color_mode == 'grayscale' else 3
    input_shape = (args.img_height, args.img_width, input_channels)

    if args.arch == 'cnn':
        model = build_cnn(input_shape, num_classes)
        ckpt_name = f"cnn_orl_best.h5"
    else:
        # For MobileNetV2, RGB is expected
        if input_channels == 1:
            print("[Info] Grayscale detected. Will internally convert to RGB for MobileNetV2.")
        model = build_mobilenetv2(input_shape, num_classes, train_base=False)
        ckpt_name = f"mobilenetv2_orl_best.h5"

    model.compile(optimizer=Adam(args.learning_rate),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    ensure_dir(args.model_dir)
    ensure_dir('reports')

    callbacks = [
        EarlyStopping(patience=8, restore_best_weights=True, monitor='val_accuracy'),
        ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6, monitor='val_loss'),
        ModelCheckpoint(os.path.join(args.model_dir, ckpt_name),
                        monitor='val_accuracy',
                        save_best_only=True,
                        save_weights_only=False)
    ]

    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=args.epochs,
        verbose=1,
        callbacks=callbacks,
    )

    # Save training curve
    plot_history(history, os.path.join('reports', f"{args.arch}_training_curve.png"))

    # Evaluate quickly on test to record headline metric
    test_metrics = model.evaluate(ds_test, verbose=0)
    print({k: v for k, v in zip(model.metrics_names, test_metrics)})

    # Save final model snapshot too
    model.save(os.path.join(args.model_dir, f"{args.arch}_orl_final.h5"))


if __name__ == '__main__':
    main()