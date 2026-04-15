# Pneumonia Detection from Chest X-Rays using DINOv2 + CNN Fusion

This project implements a deep learning pipeline for **binary chest X-ray classification** (`NORMAL` vs `PNEUMONIA`) using a hybrid architecture that fuses:

- a pretrained **DINOv2 ViT-S/14** feature extractor, and
- a custom **CNN branch** for complementary local texture learning.

The implementation is contained in the notebook `cv_final_3.ipynb`.

## Project Objective

To build a robust and high-performing computer vision model that improves pneumonia screening performance by combining transformer-level global representations with CNN-level local features.

## Dataset

- Source: [Kaggle - Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- Classes:
  - `NORMAL`
  - `PNEUMONIA`
- Split strategy used in notebook:
  - Validation split is created as **90/10** from training set.
  - Test set remains the original Kaggle test split.

Observed sample counts from run logs:

- Train: **4695**
- Validation: **521**
- Test: **624**
- Train class counts: `{0: 1207, 1: 3488}` (imbalanced)

## Model Architecture

The model (`DAViT_DL`) has three main parts:

1. **DINO branch**
   - `torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")`
   - Extracts high-level global visual embeddings.

2. **CNN branch**
   - Stacked Conv blocks with BatchNorm + ReLU + pooling.
   - Produces compact local feature vector.

3. **Fusion + Classification head**
   - Concatenates ViT and CNN vectors.
   - Fully connected fusion block + dropout.
   - Final linear classifier to 2 classes.

## Training Setup

- Framework: PyTorch
- Image size: `224 x 224`
- Batch size: `24`
- Epochs: `30`
- Optimizer: `AdamW`
- Mixed precision: enabled (`torch.amp.autocast`)
- EMA (Exponential Moving Average): enabled (`decay = 0.999`)
- Two-stage learning:
  - Freeze DINO for first `5` epochs
  - Unfreeze from epoch `6` with lower LR for DINO

### Class Imbalance Handling

- Uses `WeightedRandomSampler` based on inverse class frequency.

## Evaluation Metrics

Used metrics:

- Accuracy
- ROC-AUC
- F1-score
- Confusion matrix
- Classification report (precision/recall/F1 per class)

## Final Reported Results (Notebook Run)

Validation best:

- Best validation ROC-AUC: **0.9980**

Test set:

- Accuracy: **0.9583**
- ROC-AUC: **0.9900**
- F1-score: **0.9673**
- Confusion Matrix:
  - `[[214, 20], [6, 384]]`

Classification report highlights:

- Class `NORMAL`: Precision **0.97**, Recall **0.91**, F1 **0.94**
- Class `PNEUMONIA`: Precision **0.95**, Recall **0.98**, F1 **0.97**
- Weighted F1: **0.96**

## Files

- `cv_final_3.ipynb` - complete notebook (data prep, model, training, eval, plots)
- `README.md` - concise technical overview
- `REPORT.md` - full professional project report

## Reproducibility Notes

To reproduce as in notebook:

1. Install dependencies (`torch`, `torchvision`, `scikit-learn`, `numpy`, `opencv-python`, `matplotlib`, `seaborn`, `pandas`, etc.).
2. Configure Kaggle API credentials.
3. Download dataset and extract to `chest_xray/`.
4. Run training cell / script (`davit_optimal_B.py`) with GPU if available.
5. Evaluate using saved best EMA model (`outputs_c/best_model_ema.pt`).

## Citation / Credits

- DINOv2 (Meta AI)
- PyTorch and TorchVision
- Kaggle Chest X-Ray Pneumonia dataset by Paul Mooney
