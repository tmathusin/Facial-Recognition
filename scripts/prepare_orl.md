# Preparing ORL Faces

1. Download the dataset from Kaggle.
2. Extract into `data/att_faces/` so there are 40 subject folders with 10 images each.
3. Image size is 92x112 px grayscale. The training script handles normalization, shuffling, and augmentation.
4. Convert .pgm format to .png by running `python scripts/convert_pgm_to_png.py`

## What’s Included

- Reusable **data pipeline** (`tf.data`) with 3-way split
- Two **model options**: custom CNN and MobileNetV2 (transfer learning)
- Training with **early stopping, LR scheduling, checkpoints**
- Rich **evaluation**: classification report + confusion matrix
- Clean **plots** saved to `reports/`

## Nice-to-haves (next step)

- Streamlit demo to upload an image and return top-1 identity
- k-Fold cross validation for small datasets
- Experiment tracking (Weights & Biases) and a Model Card


