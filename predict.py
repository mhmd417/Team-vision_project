"""Quick test: python predict.py --checkpoint runs/resnet18/best_model.pt --image digit.png"""
import argparse
import cv2
from tl_model import DigitClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--image", required=True)
args = ap.parse_args()

img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise SystemExit(f"Cannot read image: {args.image}")
digit, conf = DigitClassifier(args.checkpoint).predict(img)
print(f"Predicted digit: {digit}  (confidence {conf:.2%})")
