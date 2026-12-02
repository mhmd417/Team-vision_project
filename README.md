# Person 4 – Transfer Learning (ResNet18 / MobileNetV2)

Adapts a pretrained model (ImageNet) to recognize Arabic digits 0–9. It is trained on the same data as the Custom CNN so the comparison between the two is fair.

## Files
| File | Purpose |
|---|---|
| `tl_model.py` | Model building + transforms + save/load + the `DigitClassifier` class (used by Person 3 and Person 5) |
| `train_transfer.py` | Training, evaluation, and saving results |
| `predict.py` | Quick test on a single digit image |
| `transfer_learning_colab.ipynb` | Ready-to-run notebook for Google Colab |
| `requirements.txt` | Dependencies |

## Required data layout (Person 1 must follow this)
```
data/
  train/0 … train/9
  val/0   … val/9
  test/0  … test/9
```
- The folder name must be exactly the digit (`0`–`9`). The code rejects any other names.
- Images can be any size (the code resizes them) and either grayscale or RGB (the code converts them).
- **Most important:** use the same color convention across all the data and the pipeline: either white digits on a black background (like MADBase) or the opposite. The model does not invert colors. The code detects the background automatically, but only for augmentation.

## Usage
```bash
pip install -r requirements.txt

# 1) Quick check (no data or internet needed) – must print SMOKE TEST PASSED
python train_transfer.py --smoke-test

# 2) Training
python train_transfer.py --data-dir data --arch resnet18     --out-dir runs/resnet18
python train_transfer.py --data-dir data --arch mobilenet_v2 --out-dir runs/mobilenet_v2
```
(The first run downloads the ImageNet weights automatically, so an internet connection is required – Colab has no problem with this.)

### What training does (two stages)
1. **Head only** (3 epochs): the backbone is frozen and only the new final layer (10 outputs) is trained.
2. **Fine-tuning** (12 epochs): all layers are unfrozen and training continues with a lower learning rate (`1e-4`) and a cosine scheduler.

- Input: 3 channels, `64×64` size (configurable with `--img-size`), ImageNet normalization.
- Light augmentation (rotation ±10°, translation, zoom in/out). **No flipping**, because flipping a digit changes its meaning.
- The saved model is the best epoch on the **validation** set; the test set is evaluated only once at the end.

## Outputs (inside `--out-dir`)
| File | Contents |
|---|---|
| `best_model.pt` | The model (+ the architecture, image size, and class names) |
| `metrics.json` | Test accuracy/loss, per-digit accuracy, training time, model size (MB), number of parameters, single-digit inference time (CPU/GPU) |
| `history.json` | Loss/accuracy for each epoch |
| `training_curves.png` | Loss and accuracy plot (train vs. val) |
| `confusion_matrix.png` | Confusion matrix on the test set |

These are exactly the comparison metrics required in Phase 3 (accuracy, loss, training time, model size, inference time).

## Integration with the rest of the project
```python
from tl_model import DigitClassifier

clf = DigitClassifier("runs/resnet18/best_model.pt")   # automatically uses CPU or GPU

# crops = list of digit images after segmentation, in the correct order
# (numpy uint8 from OpenCV: grayscale or BGR, or a PIL Image)
digits, confs = clf.predict_batch(crops)
number = "".join(map(str, digits))
```
- **Person 3 (Pipeline):** replace the Custom CNN call with `clf.predict_batch(crops)`. The crops must be prepared the same way as the training data (same background color).
- **Person 5 (App):** load both models once (`@st.cache_resource` in Streamlit) and add a selectbox to switch between them.
- **Person 2:** the Custom CNN must be evaluated on the same `test/` folder and the same data split.
