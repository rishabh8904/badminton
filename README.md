# BACKEND — Training & Notebooks

**Notebook-driven exploration and model training for badminton stroke classification.**

## 🔬 What's here

- `badminton-stroke.ipynb` — EDA, preprocessing, model design, training loops, and evaluation.
- Subfolders (e.g., `backhand_drive/`, `forehand_drive/`) — stroke-specific resources and data.

## 🧩 How to train

1. Prepare your dataset under the appropriate stroke folders or update the notebook paths.
2. Open `badminton-stroke.ipynb` and follow the cells to preprocess and train the model.
3. Save the best model and move it to `FRONTEND/best_gru_model.pth` for inference.

## 🧰 Requirements

- Typical ML stack: `numpy`, `pandas`, `torch`, `torchvision`, `scikit-learn`, etc. See `FRONTEND/requirment.txt` for the frontend packages and adjust for training needs.

## 🧾 Notes

- Consider version controlling trained model artifacts separately (e.g., Git LFS or an artifacts storage) rather than committing large files into the repo.
