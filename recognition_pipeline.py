"""Segmentation and recognition pipeline for Arabic-Indic digits."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Arabic_digits" / "src"))

import prepare_dataset as prep  # noqa: E402
from cnn_model import load_cnn, predict_digit  # noqa: E402


@dataclass(frozen=True)
class DigitResult:
    position: int
    digit: int
    confidence: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class RecognitionResult:
    digits: list[int]
    arabic_digits: str
    latin_number: str
    predictions: list[DigitResult]


def load_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def segment_digits(gray: np.ndarray) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]]]:
    """Segment a multi-digit image into normalized 28x28 digit crops."""
    if gray.ndim != 2:
        raise ValueError("The input image must be grayscale")

    bw = prep.binarize(gray)
    boxes = prep.find_digit_boxes(bw)
    crops = [prep.normalize_digit(bw, box) for box in boxes]
    return crops, boxes


def segment_single_digit(gray: np.ndarray) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]]]:
    """Prepare one single-digit or 28x28 MADBase-style image."""
    crop = prep.prepare_image(gray, is_photo=(gray.shape != (prep.IMG_SIZE, prep.IMG_SIZE)))
    return ([] if crop is None else [crop]), []


class DigitRecognitionPipeline:
    def __init__(self, checkpoint: str | Path | None = None, device: str = "cpu"):
        checkpoint = checkpoint or (ROOT / "best_cnn.pth")
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"Custom CNN checkpoint not found: {checkpoint}")
        self.device = device
        self.model = load_cnn(str(checkpoint), device=device)

    def recognize(
        self,
        gray: np.ndarray,
        *,
        mode: str = "multi",
    ) -> RecognitionResult:
        mode = mode.lower().strip()
        if mode not in {"multi", "single"}:
            raise ValueError("mode must be 'multi' or 'single'")

        if mode == "single":
            crops, boxes = segment_single_digit(gray)
        else:
            crops, boxes = segment_digits(gray)

        predictions = []
        for position, crop in enumerate(crops, start=1):
            digit, confidence = predict_digit(self.model, crop, device=self.device)
            box = boxes[position - 1] if boxes else (0, 0, gray.shape[1], gray.shape[0])
            predictions.append(DigitResult(position, digit, confidence, box))

        digits = [prediction.digit for prediction in predictions]
        arabic = "".join(prep.ARABIC_INDIC[digit] for digit in digits)
        return RecognitionResult(digits, arabic, "".join(map(str, digits)), predictions)

    def recognize_file(
        self,
        image_path: str | Path,
        *,
        mode: str = "multi",
    ) -> RecognitionResult:
        return self.recognize(load_image(image_path), mode=mode)


def draw_predictions(
    gray: np.ndarray,
    result: RecognitionResult,
    *,
    thickness: int | None = None,
) -> np.ndarray:
    """Draw segmentation boxes and recognized digits on an RGB image."""
    visual = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    thickness = thickness or max(1, gray.shape[0] // 150)
    for prediction in result.predictions:
        if not result.predictions or prediction.box == (0, 0, gray.shape[1], gray.shape[0]):
            continue
        x, y, w, h = prediction.box
        cv2.rectangle(visual, (x, y), (x + w, y + h), (230, 40, 40), thickness)
        label = f"{prediction.digit} ({prediction.confidence:.2f})"
        cv2.putText(
            visual,
            label,
            (x, max(y - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, gray.shape[0] / 500),
            (230, 40, 40),
            max(1, thickness),
        )
    return visual


def save_annotated_image(gray: np.ndarray, result: RecognitionResult, output_path: str | Path) -> None:
    cv2.imwrite(str(output_path), cv2.cvtColor(draw_predictions(gray, result), cv2.COLOR_RGB2BGR))


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Segment and recognize Arabic-Indic digits")
    parser.add_argument("image", help="Path to an input grayscale or color image")
    parser.add_argument("--mode", choices=("single", "multi"), default="multi")
    parser.add_argument("--checkpoint", default=str(ROOT / "best_cnn.pth"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json-output", help="Optional path for recognition JSON")
    parser.add_argument("--image-output", help="Optional path for the annotated image")
    args = parser.parse_args(argv)

    image = load_image(args.image)
    pipeline = DigitRecognitionPipeline(args.checkpoint, device=args.device)
    result = pipeline.recognize(image, mode=args.mode)

    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    if args.json_output:
        Path(args.json_output).write_text(
            json.dumps(asdict(result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.image_output:
        save_annotated_image(image, result, args.image_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
