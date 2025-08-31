# Facial Recognition on ORL Faces (Keras)

A clean, modular baseline for facial recognition on the ORL (AT&T) Faces dataset using TensorFlow/Keras. Includes reproducible data pipelines, training scripts, and evaluation utilities suitable for portfolio and benchmarking.

---

## Features

- **Custom CNN** and **MobileNetV2** (transfer learning) architectures
- **tf.data** pipeline with train/validation/test split
- **Data augmentation** for better generalization
- **Training callbacks**: early stopping, learning rate scheduling, checkpoints
- **Evaluation tools**: classification report, confusion matrix, training curves

---

## Dataset

Download the [ORL Faces Dataset](https://www.kaggle.com/datasets/kasikrit/att-database-of-faces) and extract so the folder structure looks like:

```
data/att_faces/
  s1/
    1.pgm
    2.pgm
    ...
  s2/
  ...
  s40/
```

Images are grayscale, 92x112 pixels, with 40 subjects × 10 images each.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
---

## Image Formatting

```bash
python scripts/convert_pgm_to_png.py # converts images from .pgm to .png
```
---

## Training

```bash
python -m src.train \
  --data_dir data/att_faces \
  --arch cnn \
  --img_height 112 --img_width 92 \
  --batch_size 32 --epochs 50 \
  --augment
```

---

## Evaluation

```bash
python -m src.evaluate \
  --data_dir data/att_faces \
  --model_path models/cnn_orl_best.h5
```

This outputs:

- Accuracy, precision, recall, F1-score
- Confusion matrix (`reports/confusion_matrix.png`)

---

## Notes

- For **MobileNetV2** transfer learning:
  ```bash
  python -m src.train --arch mobilenetv2 --color_mode grayscale --img_height 160 --img_width 160
  ```
  Grayscale is automatically converted to RGB.
- Increase `--epochs` and lower `--learning_rate` to push accuracy above 90%.

---

## Project Structure

```
facial-recognition-dl/
├── README.md
├── requirements.txt
├── data/
├── models/
├── reports/
├── src/
│   ├── config.py
│   ├── data.py
│   ├── models.py
│   ├── utils.py
│   ├── train.py
│   └── evaluate.py
└── scripts/
    └── prepare_orl.md
```

---
## Troubleshooting

### 1) “pip install python==3.12.0” fails

You can’t install Python itself with pip. Install Python from your OS (python.org, Homebrew, apt, winget), then create a virtual environment **with that interpreter**.

- **Windows**
  ```bat
  py --list                     # see installed versions
  py -3.12 -m venv .venv        # create venv with Python 3.12
  .\.venv\Scripts\activate
  python -m pip install --upgrade pip setuptools wheel
  ```
- **macOS**
  ```bash
  brew install python@3.12
  python3.12 -m venv .venv && source .venv/bin/activate
  python -m pip install --upgrade pip setuptools wheel
  ```
- **Ubuntu/Debian**
  ```bash
  sudo apt update && sudo apt install -y python3.12 python3.12-venv python3.12-dev
  python3.12 -m venv .venv && source .venv/bin/activate
  python -m pip install --upgrade pip setuptools wheel
  ```

### 2) “Could not find a version that satisfies the requirement tensorflow …” / “No matching distribution found”

This means your **Python version** and **TensorFlow wheel** don’t match for your OS/CPU. Fixes:

- **If on Python 3.12** → use TF **2.16 – <2.20**:
  ```bash
  pip install "tensorflow>=2.16,<2.20"
  ```
- **If that still fails on your platform** (older Windows, certain CPUs) → create a **Python 3.11** venv and install TF **2.15**:
  ```bash
  # Windows
  deactivate
  py -3.11 -m venv .venv
  .\.venv\Scripts\activate
  python -m pip install --upgrade pip setuptools wheel
  pip install "tensorflow==2.15.*"
  ```
- **Apple Silicon (M1/M2/M3)**: prefer the Apple builds
  ```bash
  pip install tensorflow-macos tensorflow-metal
  ```

Also ensure pip is recent:

```bash
python -m pip install --upgrade pip
```

Our `requirements.txt` already uses environment markers:

```text
tensorflow>=2.16,<2.20 ; python_version >= "3.12"
tensorflow==2.15.*      ; python_version <  "3.12"
```

If you still hit issues, temporarily install TensorFlow first, then run `pip install -r requirements.txt`.

### 3) The venv is using the wrong Python

Check which interpreter your venv is using:

```bash
python -V
which python   # macOS/Linux
where python   # Windows
```

Recreate the venv explicitly with the desired version (examples above). On Windows, always prefer `py -3.12` / `py -3.11` when creating the venv.

### 4) OpenCV install errors on Linux

If `opencv-python` fails to build, switch to the prebuilt headless wheel:

```bash
pip uninstall -y opencv-python && pip install opencv-python-headless
```

### 5) Quick sanity check

Run this after installing to confirm everything lines up:

```bash
python -c "import sys, tensorflow as tf; print(sys.version); print(tf.__version__)"
```
## Future Enhancements

- Streamlit demo for interactive face matching
- k-Fold cross validation for small datasets
- Integration with Weights & Biases for experiment tracking

