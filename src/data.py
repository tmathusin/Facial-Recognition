from typing import Tuple
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory

def _split_splits(val_split: float, test_split: float):
    assert 0 < val_split < 1 and 0 < test_split < 1 and (val_split + test_split) < 1
    train_split = 1.0 - val_split - test_split
    return train_split, val_split, test_split

def load_datasets(
    data_dir: str,
    img_height: int,
    img_width: int,
    color_mode: str,
    batch_size: int,
    val_split: float,
    test_split: float,
    seed: int,
    augment: bool,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, int]:
    """Create stratified train/val/test tf.data datasets from a directory layout.
    Expected layout: data_dir/class_x/*.png ...
    """
    train_split, v_split, t_split = _split_splits(val_split, test_split)

    # Keras image_dataset_from_directory doesn't support 3-way split directly, so
    # we do two passes using a common seed: first get train+val, then derive test.
    ds_all = image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='int',
        color_mode=color_mode,
        image_size=(img_height, img_width),
        shuffle=True,
        seed=seed,
        batch_size=batch_size,
        validation_split=v_split + t_split,
        subset='training',
    )
    ds_holdout = image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='int',
        color_mode=color_mode,
        image_size=(img_height, img_width),
        shuffle=True,
        seed=seed,
        batch_size=batch_size,
      validation_split=v_split + t_split,
        subset='validation',
    )
    # Now split holdout into val and test using cardinality ratio
    total = ds_holdout.cardinality().numpy()
    val_count = int(total * (v_split / (v_split + t_split)))
    ds_val = ds_holdout.take(val_count)
    ds_test = ds_holdout.skip(val_count)

    class_names = ds_all.class_names

    AUTOTUNE = tf.data.AUTOTUNE

    def preprocess(x, y):
        x = tf.cast(x, tf.float32) / 255.0

        # Ensure shape is rank-4: (batch_or_img, H, W, C)
        # If last dimension is missing, add channel axis
        if x.shape.rank == 3:  # static check
            x = tf.expand_dims(x, -1)

        # Resize to match CLI-specified dimensions
        x = tf.image.resize(x, [img_height, img_width])

        return x, y


    def maybe_augment(x, y):
        if aug_layer is not None:
            x = aug_layer(x)
        return x, y

    ds_train = ds_all.map(preprocess, num_parallel_calls=AUTOTUNE)
    if augment:
        ds_train = ds_train.map(maybe_augment, num_parallel_calls=AUTOTUNE)

    ds_val = ds_val.map(preprocess, num_parallel_calls=AUTOTUNE)
    ds_test = ds_test.map(preprocess, num_parallel_calls=AUTOTUNE)

    ds_train = ds_train.cache().shuffle(1000, seed=seed).prefetch(AUTOTUNE)
    ds_val = ds_val.cache().prefetch(AUTOTUNE)
    ds_test = ds_test.cache().prefetch(AUTOTUNE)

    return ds_train, ds_val, ds_test, len(class_names)