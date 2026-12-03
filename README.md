# Arabic-Indic Digit Recognition — Transfer Learning Models

This package provides a reusable `models.py` for the handwritten Arabic-Indic
digit project (digits 0–9), using PyTorch.

## Included models
- `custom_cnn`: baseline CNN trained from scratch.
- `resnet18`: ImageNet-pretrained ResNet18 for Transfer Learning.
- `mobilenet_v2`: ImageNet-pretrained MobileNetV2 for Transfer Learning.

All models return 10 logits per image. The pretrained models accept grayscale
input `[B, 1, H, W]` and internally replicate it to three channels.

## 1. Install dependencies

```bash
pip install torch torchvision
```

For pretrained weights, an internet connection may be needed the first time
you build the model with `pretrained=True`. The weights are then cached locally
by Torch.

## 2. Put the file in your project

Copy `models.py` into your project's `src/` folder (or keep it beside your
training script). Import it using the matching Python path.

Example if it is in `src/models.py`:

```python
from src.models import build_model

model = build_model(
    model_name="resnet18",  # or "mobilenet_v2" or "custom_cnn"
    num_classes=10,
    pretrained=True,
    freeze_backbone=True,
)
```

## 3. Training setup

```python
import torch
import torch.nn as nn
from src.models import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model(
    "resnet18",
    num_classes=10,
    pretrained=True,
    freeze_backbone=True,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    (p for p in model.parameters() if p.requires_grad),
    lr=1e-3,
)

# In your training loop:
# images: [batch, 1, H, W] float tensors
# labels: [batch] integer class IDs from 0 to 9
images = images.to(device)
labels = labels.to(device).long()

optimizer.zero_grad()
logits = model(images)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```

To fine-tune the whole pretrained network after training the new head, rebuild
with `freeze_backbone=False` and use a smaller learning rate, for example
`1e-4` or `1e-5`.

## 4. Important preprocessing notes

- Keep labels as integer IDs `0, 1, ..., 9`; do not one-hot encode labels when
  using `CrossEntropyLoss`.
- Input tensors must be `[B, 1, H, W]` (or `[B, 3, H, W]` for pretrained
  models) and floating point.
- The pretrained backbones were originally trained on ImageNet RGB images.
  This implementation replicates grayscale into RGB, but it does **not**
  resize or normalize automatically. Use the same image size and preprocessing
  consistently in training, validation, testing, and inference.
- For a simple initial experiment, resize images to `224x224`, convert to
  tensor, then normalize each replicated RGB channel with ImageNet mean
  `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
  Because all three channels originate from the same grayscale image, using
  ImageNet normalization is a practical starting point; compare validation
  performance with normalization suited to your dataset if needed.
- If your existing pipeline uses a different input size or normalization,
  keep it consistent and validate the results. Do not mix preprocessing
  conventions between training and inference.

## 5. Run the basic interface test

From the folder containing `models.py`:

```bash
python models.py
```

The script creates all three models without downloading pretrained weights,
passes a dummy grayscale batch through each, and checks that each output has
shape `[2, 10]`. This verifies the model interfaces and output dimensions; it
does not measure accuracy or prove compatibility with every part of your
project pipeline.

## Project integration checklist

1. Confirm the dataset labels map correctly to digits 0–9.
2. Confirm the dataset loader returns image tensors `[B, 1, H, W]`.
3. Use the same preprocessing for train/validation/test/inference.
4. Train using `CrossEntropyLoss` with integer labels.
5. Save the best checkpoint based on validation performance.
6. Evaluate once on the held-out test set and report accuracy plus a confusion
   matrix (and per-class metrics if required).
7. Compare Custom CNN, ResNet18, and MobileNetV2 on the same data splits.

## Scope / limitations

This file supplies model architectures and transfer-learning setup. It does
not include your dataset, training loop, evaluation pipeline, Arabic digit
segmentation, or Streamlit interface. Those components must be connected to
this module in your existing project.
