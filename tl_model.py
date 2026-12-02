"""
tl_model.py  --  Person 4: Transfer Learning (Arabic-Indic digit recognition)

Shared helpers:
  * build_model()      -> ResNet18 / MobileNetV2 with a new 10-class head
  * transforms         -> ImageNet-style preprocessing (3 channels + ImageNet mean/std)
  * save/load_checkpoint
  * DigitClassifier    -> the class Person 3 (pipeline) and Person 5 (app) should use

Digit class == folder name (0..9). Image polarity (white-on-black or black-on-white)
must be the SAME in training and inference -- this module never inverts images.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_ARCHS = ("resnet18", "mobilenet_v2")
NUM_CLASSES = 10


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(arch="resnet18", pretrained=True, num_classes=NUM_CLASSES, dropout=0.2):
    """Load an ImageNet pre-trained model and replace its last layer with `num_classes` outputs."""
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"arch must be one of {SUPPORTED_ARCHS}, got '{arch}'")
    return model


def head_parameters(model, arch):
    return model.fc.parameters() if arch == "resnet18" else model.classifier.parameters()


def set_backbone_trainable(model, arch, trainable):
    """trainable=False -> only the new head is trained (feature extraction).
       trainable=True  -> the whole network is fine-tuned."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_parameters(model, arch):
        p.requires_grad = True


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def eval_transform(img_size):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),   # pre-trained nets expect 3 channels
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(img_size, bg_fill=0):
    """Light augmentation. NO horizontal flip (it would change the digit's meaning).
    bg_fill = background gray level (0 = black background, 255 = white background)."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1),
                                shear=5, fill=int(bg_fill)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --------------------------------------------------------------------------- #
# Checkpoint
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, arch, img_size, class_names, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": arch,
        "img_size": int(img_size),
        "class_names": list(class_names),
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "state_dict": model.state_dict(),
        "extra": extra or {},
    }, str(path))


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(str(path), map_location=device)
    model = build_model(ckpt["arch"], pretrained=False)   # weights come from the checkpoint
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


# --------------------------------------------------------------------------- #
# Inference wrapper  (use this in the segmentation pipeline and in the app)
# --------------------------------------------------------------------------- #
class DigitClassifier:
    """
    clf = DigitClassifier("best_model.pt")
    digit, conf = clf.predict(crop)                 # crop = numpy uint8 (gray or BGR) or PIL image
    digits, confs = clf.predict_batch([c1, c2, c3]) # list of crops, in reading order
    number = "".join(map(str, digits))
    """

    def __init__(self, checkpoint_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.ckpt = load_checkpoint(checkpoint_path, self.device)
        self.img_size = self.ckpt["img_size"]
        self.class_names = self.ckpt["class_names"]
        self.tf = eval_transform(self.img_size)

    @staticmethod
    def _to_pil(img):
        if isinstance(img, Image.Image):
            return img.convert("L")
        a = np.asarray(img)
        if a.dtype != np.uint8:
            a = a.astype(np.float32)
            if a.max() <= 1.0:
                a = a * 255.0
            a = np.clip(a, 0, 255).astype(np.uint8)
        if a.ndim == 3:
            if a.shape[2] == 4:
                a = a[..., :3]
            if a.shape[2] == 3:      # OpenCV order: BGR
                a = (0.114 * a[..., 0] + 0.587 * a[..., 1] + 0.299 * a[..., 2]).astype(np.uint8)
            else:
                a = a[..., 0]
        return Image.fromarray(a)

    @torch.no_grad()
    def predict_batch(self, imgs):
        if len(imgs) == 0:
            return [], []
        x = torch.stack([self.tf(self._to_pil(i)) for i in imgs]).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)
        conf, idx = probs.max(dim=1)
        digits = [int(self.class_names[i]) for i in idx.tolist()]
        return digits, conf.tolist()

    def predict(self, img):
        digits, confs = self.predict_batch([img])
        return digits[0], confs[0]
