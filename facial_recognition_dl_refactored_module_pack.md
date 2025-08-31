# Troubleshooting

### ❌ Error: `Could not find a version that satisfies the requirement tensorflow>=2.13`

This happens when your Python version and TensorFlow version are incompatible.

---

## 🛠 How to Fix

### 1️⃣ **Check Your Python Version**

```bash
python -V
```

- **Python 3.12** → Requires TensorFlow 2.16.0 or later
- **Python 3.11 or lower** → TensorFlow 2.15.x is recommended

---

### 2️⃣ **Install Python (if needed)**

You cannot install Python with pip (`pip install python` will fail). Instead:

- **Windows**: [Download Python 3.12](https://www.python.org/downloads/release/python-3120/) and tick "Add Python to PATH"
- **macOS**: `brew install python@3.12`
- **Ubuntu/Debian**:

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev
```

---

### 3️⃣ **Create a Virtual Environment with the Correct Version**

```bash
# For Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# For Python 3.11
python3.11 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

---

### 4️⃣ **Upgrade pip and Install Requirements**

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

If TensorFlow fails, install it explicitly based on your Python version:

```bash
# Python 3.12
pip install "tensorflow>=2.16,<2.20"

# Python 3.11 or lower
pip install "tensorflow==2.15.*"
```

---

### 5️⃣ **Example requirements.txt with Environment Markers**

```text
tensorflow>=2.16,<2.20 ; python_version >= "3.12"
tensorflow==2.15.*     ; python_version < "3.12"
numpy
matplotlib
scikit-learn
pandas
opencv-python
```

This ensures `pip` picks the correct TensorFlow version automatically.

---

### ✅ Verify Installation

```bash
python -c "import sys, tensorflow as tf; print(sys.version); print(tf.__version__)"
```

This should show your Python version and a matching TensorFlow version without errors.



## 🛠️ Troubleshooting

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

## 🌟 Future Enhancements

- Streamlit demo for interactive face matching
- k-Fold cross validation for small datasets
- Integration with Weights & Biases for experiment tracking

