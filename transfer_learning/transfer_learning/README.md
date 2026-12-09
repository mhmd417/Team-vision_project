# Person 4 - Transfer Learning (ResNet18 / MobileNetV2)

This module adapts ImageNet-pretrained models to recognize Arabic-Indic digits `0` through `9`. It uses the same processed dataset as the custom CNN for a fair comparison.

## Files

| File | Purpose |
|---|---|
| `tl_model.py` | Build models, transforms, checkpoint handling, and `DigitClassifier` |
| `train_transfer.py` | Train, evaluate, and save transfer-learning models |
| `predict.py` | Quick inference test for one digit |
| `transfer_learning_colab.ipynb` | Google Colab notebook |
| `requirements.txt` | Python dependencies |

## Required Dataset Structure

```text
data/
  train/0 ... train/9
  val/0   ... val/9
  test/0  ... test/9
```

- Folder names must be exactly `0` through `9`; the loader rejects other names.
- Images may have any size because the code resizes them automatically.
- Grayscale and RGB images are supported and converted consistently.
- Training and inference must use the same digit polarity: black digit on white background or white digit on black background. This module does not automatically invert images.

## Running

```bash
pip install -r requirements.txt

# Offline smoke test with synthetic data
python train_transfer.py --smoke-test

# Training
python train_transfer.py --data-dir data --arch resnet18 --out-dir runs/resnet18
python train_transfer.py --data-dir data --arch mobilenet_v2 --out-dir runs/mobilenet_v2
```

The first run may download pretrained ImageNet weights and therefore requires internet access.

## Training Stages

1. **Head-only stage:** Freeze the backbone and train only the new 10-class head.
2. **Fine-tuning stage:** Train all layers with a smaller learning rate.

- Input: three channels at `64x64` by default.
- Normalization: ImageNet mean and standard deviation.
- Augmentation: small rotations, translations, scaling, and shear.
- Horizontal flipping is not used because it changes digit meaning.
- The checkpoint with the highest validation accuracy and lowest validation loss is saved.
- The test set is evaluated once with the final best checkpoint.

## Outputs

Inside the selected `--out-dir`:

| File | Contents |
|---|---|
| `best_model.pt` | Model, architecture, image size, and class names |
| `metrics.json` | Test accuracy/loss, per-digit accuracy, training time, model size, parameters, and CPU/GPU inference time |
| `history.json` | Loss and accuracy for every epoch |
| `training_curves.png` | Training and validation curves |
| `confusion_matrix.png` | Test-set confusion matrix |

## Integration

```python
from tl_model import DigitClassifier

clf = DigitClassifier("runs/resnet18/best_model.pt")
digits, confidences = clf.predict_batch(crops)
number = "".join(map(str, digits))
```

- Segmentation crops must use the same polarity and preprocessing as the training dataset.
- The application should load one checkpoint at a time with caching and display clear missing-checkpoint warnings.
- All models should be evaluated on the same test split.
