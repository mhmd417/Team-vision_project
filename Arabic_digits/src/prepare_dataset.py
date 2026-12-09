import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
STUDENT_SRC = "custom_dataset"

MADBASE_DIGIT = re.compile(r"digit(\d)", re.IGNORECASE)
MADBASE_WRITER = re.compile(r"writer(\d+)", re.IGNORECASE)
STUDENT_WRITER = re.compile(r"^p(\d+)$", re.IGNORECASE)

IMG_SIZE = 28
PAD_RATIO = 0.15
MIN_BOX_H_RATIO = 0.05
MIN_AREA_RATIO = 0.0003
BLUR_KSIZE = 3


@dataclass
class Sample:
    path: Path
    label: int
    source: str
    writer: str
    is_photo: bool


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return img


def binarize(gray, blur_ksize=BLUR_KSIZE):
    src = gray
    if blur_ksize and blur_ksize > 1:
        src = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    _, bw = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if np.mean(bw > 0) > 0.5:
        bw = cv2.bitwise_not(bw)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)


def find_digit_boxes(bw, min_h_ratio=MIN_BOX_H_RATIO, min_area_ratio=MIN_AREA_RATIO):
    h_img, w_img = bw.shape
    min_h = min_h_ratio * h_img
    min_area = min_area_ratio * h_img * w_img

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area < min_area and h < min_h:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda box: box[0])
    return boxes


def center_by_mass(img):
    moments = cv2.moments(img)
    if moments["m00"] == 0:
        return img
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    shift = np.float32([[1, 0, img.shape[1] / 2 - cx],
                        [0, 1, img.shape[0] / 2 - cy]])
    return cv2.warpAffine(shift=shift, src=img, dsize=(img.shape[1], img.shape[0]))


def normalize_digit(bw, box=None):
    if box is not None:
        x, y, w, h = box
        bw = bw[y:y + h, x:x + w]

    h, w = bw.shape
    side = max(h, w)
    square = np.zeros((side, side), np.uint8)
    yo, xo = (side - h) // 2, (side - w) // 2
    square[yo:yo + h, xo:xo + w] = bw

    pad = int(round(side * PAD_RATIO))
    square = cv2.copyMakeBorder(square, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(square, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = center_by_mass(img)
    return 255 - img


def preprocess_photo(gray):
    bw = binarize(gray)
    boxes = find_digit_boxes(bw)
    if not boxes:
        return None
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[0] + box[2] for box in boxes)
    y1 = max(box[1] + box[3] for box in boxes)
    return normalize_digit(bw, (x0, y0, x1 - x0, y1 - y0))


def prepare_image(gray, is_photo):
    if not is_photo and gray.shape == (IMG_SIZE, IMG_SIZE):
        return gray
    return preprocess_photo(gray)


def writer_id(path, source):
    stem = path.stem
    if source == STUDENT_SRC:
        match = STUDENT_WRITER.match(stem)
        return f"{source}:p{int(match.group(1))}" if match else f"{source}:{stem}"
    match = MADBASE_WRITER.search(stem)
    return f"{source}:w{int(match.group(1))}" if match else f"{source}:{stem}"


def collect_samples(src_dirs):
    samples = []
    for src in map(Path, src_dirs):
        if not src.is_dir():
            raise SystemExit(f"[error] folder not found: {src}")
        for file_path in sorted(src.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in IMG_EXTS:
                continue
            label = None
            if file_path.parent.name.strip().isdigit() and int(file_path.parent.name) < 10:
                label = int(file_path.parent.name)
            else:
                match = MADBASE_DIGIT.search(file_path.stem)
                if match:
                    label = int(match.group(1))
            if label is None:
                print(f"[skip] cannot find label: {file_path}")
                continue
            samples.append(Sample(
                path=file_path,
                label=label,
                source=src.name,
                writer=writer_id(file_path, src.name),
                is_photo=(src.name == STUDENT_SRC),
            ))
    return samples


def dedupe_photos(samples):
    seen, output = {}, []
    for sample in samples:
        if not sample.is_photo:
            output.append(sample)
            continue
        digest = hashlib.md5(sample.path.read_bytes()).hexdigest()
        if digest in seen:
            print(f"[dup] {sample.path} == {seen[digest]}")
            continue
        seen[digest] = sample.path
        output.append(sample)
    return output


def pick_student_test_writers(samples, n_writers, seed):
    writers = sorted({sample.writer for sample in samples if sample.source == STUDENT_SRC})
    random.Random(seed).shuffle(writers)
    chosen = set(writers[:n_writers])
    held = [sample for sample in samples if sample.writer in chosen]
    rest = [sample for sample in samples if sample.writer not in chosen]
    if n_writers > len(writers):
        print(f"[warning] requested {n_writers} student writers, found {len(writers)}")
    return held, rest, sorted(chosen)


def split_by_writer(samples, val_ratio, test_ratio, seed):
    writers = sorted({sample.writer for sample in samples})
    random.Random(seed).shuffle(writers)
    n = len(writers)
    n_test = round(n * test_ratio)
    n_val = round(n * val_ratio)
    test_writers = set(writers[:n_test])
    val_writers = set(writers[n_test:n_test + n_val])

    output = {"train": [], "val": [], "test": []}
    for sample in samples:
        if sample.writer in test_writers:
            output["test"].append(sample)
        elif sample.writer in val_writers:
            output["val"].append(sample)
        else:
            output["train"].append(sample)
    return output


def check_no_writer_overlap(splits):
    names = list(splits)
    for i, split_a in enumerate(names):
        for split_b in names[i + 1:]:
            writers_a = {sample.writer for sample in splits[split_a]}
            writers_b = {sample.writer for sample in splits[split_b]}
            common = writers_a & writers_b
            if common:
                raise SystemExit(f"[error] writers in both {split_a} and {split_b}: {sorted(common)[:5]}")


def save_preview(out, preview):
    rows = []
    for digit in range(10):
        images = preview[digit]["mad"] + preview[digit]["stu"]
        row = np.full((IMG_SIZE, 10 * (IMG_SIZE + 2)), 128, np.uint8)
        for index, image in enumerate(images):
            row[:, index * (IMG_SIZE + 2):index * (IMG_SIZE + 2) + IMG_SIZE] = image
        rows.append(row)
    grid = np.vstack(rows)
    cv2.imwrite(str(out / "preview_train.png"),
                cv2.resize(grid, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))


def run_prepare(args):
    if not (0 <= args.val_ratio < 1 and 0 <= args.test_ratio < 1
            and args.val_ratio + args.test_ratio < 1):
        raise SystemExit("[error] val_ratio and test_ratio must be >= 0 and sum to less than 1")

    out = Path(args.out).resolve()
    if out.exists():
        if not args.overwrite:
            raise SystemExit(
                f"[error] output folder already exists: {out}. Use --overwrite to replace it."
            )
        if out == Path.cwd().resolve() or out == out.anchor:
            raise SystemExit("[error] refusing to delete repository root or filesystem root")
        shutil.rmtree(out)

    pool = dedupe_photos(collect_samples(args.train_src))
    official_test = collect_samples(args.test_src) if args.test_src else []

    held, pool, held_writers = [], pool, []
    if args.student_test_writers > 0:
        held, pool, held_writers = pick_student_test_writers(
            pool, args.student_test_writers, args.seed)

    test_ratio = 0.0 if official_test else args.test_ratio
    parts = split_by_writer(pool, args.val_ratio, test_ratio, args.seed)
    parts["test"] = parts["test"] + official_test + held
    check_no_writer_overlap(parts)

    print(f"train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}")

    out.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    preview = {digit: {"mad": [], "stu": []} for digit in range(10)}
    for split in ("train", "val", "test"):
        for index, sample in enumerate(parts[split]):
            try:
                gray = load_gray(sample.path)
            except Exception as error:
                skipped.append((str(sample.path), str(error)))
                continue
            image = prepare_image(gray, sample.is_photo)
            if image is None:
                skipped.append((str(sample.path), "no ink found"))
                continue

            destination_dir = out / split / str(sample.label)
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination = destination_dir / f"{sample.source}_{index:05d}.png"
            cv2.imwrite(str(destination), image)
            rows.append((split, sample.label, sample.source, sample.writer,
                         destination.relative_to(out).as_posix()))
            key = "stu" if sample.is_photo else "mad"
            if split == "train" and len(preview[sample.label][key]) < 5:
                preview[sample.label][key].append(image)

    save_preview(out, preview)

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "label", "arabic_digit", "source", "writer", "path"])
        for split, label, source, sample_writer, relative in rows:
            writer.writerow([split, label, ARABIC_INDIC[label], source,
                             sample_writer, relative])

    counts = {split: {str(digit): 0 for digit in range(10)}
              for split in ("train", "val", "test")}
    for split, label, _, _, _ in rows:
        counts[split][str(label)] += 1

    meta = {
        "img_size": IMG_SIZE,
        "format": "grayscale PNG, black digit on white background (MADBase style)",
        "class_map": {str(index): ARABIC_INDIC[index] for index in range(10)},
        "split_seed": args.seed,
        "train_sources": args.train_src,
        "test_sources": args.test_src,
        "student_test_writers": held_writers,
        "writers": {split: len({row[3] for row in rows if row[0] == split})
                    for split in ("train", "val", "test")},
        "counts": counts,
        "skipped": skipped,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")

    print("done ->", out)
    for split in ("train", "val", "test"):
        print(f"  {split:5s}: {sum(counts[split].values())} images")
    if skipped:
        print(f"  skipped: {len(skipped)} (see meta.json)")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Arabic-Indic digit preprocessing")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="build train/val/test dataset")
    prepare_parser.add_argument("--train_src", nargs="+", required=True)
    prepare_parser.add_argument("--test_src", nargs="*", default=[])
    prepare_parser.add_argument("--out", default="data/processed")
    prepare_parser.add_argument("--val_ratio", type=float, default=0.15)
    prepare_parser.add_argument("--test_ratio", type=float, default=0.15)
    prepare_parser.add_argument("--seed", type=int, default=42)
    prepare_parser.add_argument("--student_test_writers", type=int, default=4)
    prepare_parser.add_argument("--overwrite", action="store_true",
                                help="replace an existing output directory")
    prepare_parser.set_defaults(func=run_prepare)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
