# Arabic-Indic Digit Recognition

This project recognizes handwritten Arabic-Indic digits (0–9) and compares a custom CNN with transfer-learning models based on ResNet18 and MobileNetV2.

## Models

- **Custom CNN:** Trained from scratch and uses `28x28` grayscale images.
- **ResNet18:** ImageNet-pretrained model with fine-tuning support.
- **MobileNetV2:** ImageNet-pretrained model with fine-tuning support.

## Requirements

```bash
pip install -r requirements.txt
```

Training the transfer-learning models requires internet access the first time ImageNet weights are downloaded.

## Dataset Preparation

The project expects MADBase and student data to be organized as follows:

```text
Arabic_digits/
  madbase/
  custom_dataset/
    0/ ... 9/
```

Generate the training, validation, and test datasets with:

```bash
python Arabic_digits/src/prepare_dataset.py prepare \
  --train_src Arabic_digits/madbase/MAHDBase_TrainingSet \
              Arabic_digits/custom_dataset \
  --test_src Arabic_digits/madbase/MAHDBase_TestingSet \
  --out Arabic_digits/data/processed \
  --seed 42
```

Dataset preparation splits the samples by writer to prevent data leakage and generates:

- `manifest.csv`
- `meta.json`
- `preview_train.png`
- `train/`, `val/`, and `test/` directories

If `--test_src` is omitted, the test set is created by splitting writers according to `--test_ratio`.

To replace an existing output directory, explicitly add `--overwrite`:

```bash
python Arabic_digits/src/prepare_dataset.py prepare --out Arabic_digits/data/processed --overwrite
```

## Training

### Custom CNN

Use `Custom_CNN.ipynb` or the model in `cnn_model.py` after preparing the dataset.

Save the training outputs as:

```text
best_cnn.pth
cnn_metrics.json
history.csv
cnn_confusion_matrix.png
cnn_curves.png
```

### ResNet18

```bash
python train_transfer.py \
  --data-dir Arabic_digits/data/processed \
  --arch resnet18 \
  --out-dir runs/resnet18
```

### MobileNetV2

```bash
python train_transfer.py \
  --data-dir Arabic_digits/data/processed \
  --arch mobilenet_v2 \
  --out-dir runs/mobilenet_v2
```

The transfer-learning models train in two stages: classifier-head training, followed by fine-tuning the full network with a smaller learning rate.

Each transfer-learning run saves:

- `best_model.pt`
- `metrics.json`
- `history.json`
- `training_curves.png`
- `confusion_matrix.png`

Run a fast offline smoke test with:

```bash
python train_transfer.py --smoke-test
```

## Streamlit Application

After training the models:

```bash
streamlit run app.py
```

The application provides:

- Single-digit and multi-digit recognition.
- Comparison of all available models.
- Confidence and inference-time results.
- Training metrics and confusion matrices.
- CSV export of prediction results.

If a checkpoint is missing, the application reports a warning by default. Demo models can be enabled only for UI development; they must not be used in the project report.

## Recognition Pipeline

Recognize a single digit:

```bash
python recognition_pipeline.py image.png --mode single
```

Recognize multiple digits:

```bash
python recognition_pipeline.py image.png --mode multi \
  --json-output result.json \
  --image-output annotated.png
```

Test a transfer-learning model:

```bash
python predict.py \
  --checkpoint runs/resnet18/best_model.pt \
  --image digit.png
```

## Tests

```bash
python -m unittest test_recognition_pipeline.py -v
```

Install the dependencies before running tests. The current tests validate pipeline behavior and do not prove the accuracy of trained models.

## Fair Comparison Guidelines

1. Use the same test directory for every model.
2. Use the same seed and writer-based split.
3. Evaluate the test set only once, after training and validation-based model selection.
4. Compare Accuracy, Loss, Training Time, Model Size, Inference Time, and per-class metrics.
5. Include a confusion matrix for each model and do not compare results from different splits or datasets.

## Preprocessing Notes

The custom CNN uses `28x28` grayscale images with a black digit on a white background. ResNet18 and MobileNetV2 use three channels and `64x64` images by default with ImageNet normalization. Inference preprocessing must match training preprocessing.
