import numpy as np
import torch, torch.nn as nn

IMG_SIZE = 28
MEAN, STD = 0.5, 0.5
ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"


class DigitCNN(nn.Module):
    """Small CNN for 28x28 grayscale digits -> 10 classes."""
    def __init__(self, num_classes=10, dropout=0.4):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )
        self.features = nn.Sequential(
            block(1, 32),  block(32, 32),  nn.MaxPool2d(2), nn.Dropout2d(0.1),   # 28 -> 14
            block(32, 64), block(64, 64),  nn.MaxPool2d(2), nn.Dropout2d(0.1),   # 14 -> 7
            block(64, 128),                nn.MaxPool2d(2),                      # 7  -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def preprocess_for_cnn(gray):
    """gray: 28x28 uint8 numpy array, black digit on white background.
    Returns a float tensor of shape (1, 1, 28, 28) ready for the model."""
    x = torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0)
    x = (x - MEAN) / STD
    return x.unsqueeze(0).unsqueeze(0)


def load_cnn(path="best_cnn.pth", device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = DigitCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_digit(model, gray, device="cpu"):
    """Returns (digit 0-9, confidence)."""
    logits = model(preprocess_for_cnn(gray).to(device))
    probs = torch.softmax(logits, dim=1)[0]
    conf, idx = probs.max(0)
    return int(idx), float(conf)
