import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
STUDENT_SRC = "custom_dataset"

MADBASE_DIGIT = re.compile(r"digit(\d)", re.IGNORECASE)     # writer150_pass09_digit9.bmp
MADBASE_WRITER = re.compile(r"writer(\d+)", re.IGNORECASE)  # writer150
STUDENT_WRITER = re.compile(r"^p(\d+)$", re.IGNORECASE)     # p5.jpeg = writer p5

# Shared settings - must be the same for every model in the project
IMG_SIZE = 28            # same size as MADBase (28x28)
PAD_RATIO = 0.15         # margin around the digit, relative to its size
MIN_BOX_H_RATIO = 0.05   # blob height threshold (relative to image height)
MIN_AREA_RATIO = 0.0003  # blob area threshold (relative to image area)
BLUR_KSIZE = 3           # applied to student photos only


@dataclass
class Sample:
    path: Path
    label: int
    source: str    # name of the folder it came from
    writer: str    # who wrote it: used to split without leakage
    is_photo: bool # True = raw photo that needs preprocessing


# ----------------------------------------------------------------------
# Shared image helpers (import these in other parts of the project)
# ----------------------------------------------------------------------
def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return img


def binarize(gray, blur_ksize=BLUR_KSIZE):
    """Return a mask: ink = 255, paper = 0."""
    src = gray
    if blur_ksize and blur_ksize > 1:
        src = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    _, bw = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Polarity check: ink should be the minority of pixels.
    if np.mean(bw > 0) > 0.5:
        bw = cv2.bitwise_not(bw)

    # Join strokes that belong to the same digit (e.g. the 2 and 6 hooks).
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)


def find_digit_boxes(bw, min_h_ratio=MIN_BOX_H_RATIO, min_area_ratio=MIN_AREA_RATIO):
    """Return boxes (x, y, w, h) of digit-sized ink blobs, sorted left to right."""
    h_img, w_img = bw.shape
    min_h = min_h_ratio * h_img
    min_area = min_area_ratio * h_img * w_img

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        # Keep small blobs (the zero is just a dot); drop only specks that are
        # tiny in BOTH area and size.
        if area < min_area and h < min_h:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])  # Arabic-Indic numbers are read left -> right
    return boxes


def center_by_mass(img):
    """Shift the digit so its center of mass is in the middle (like MNIST)."""
    m = cv2.moments(img)
    if m["m00"] == 0:
        return img
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]
    shift = np.float32([[1, 0, img.shape[1] / 2 - cx],
                        [0, 1, img.shape[0] / 2 - cy]])
    return cv2.warpAffine(img, shift, (img.shape[1], img.shape[0]))


def normalize_digit(bw, box=None):
    """Crop (optional), pad to square, add margin, resize to IMG_SIZE, center.
    Input mask: ink = 255. Output: black ink (0) on white (255), MADBase style."""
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
    """For raw photos that contain ONE digit. Returns IMG_SIZE x IMG_SIZE or None."""
    bw = binarize(gray)
    boxes = find_digit_boxes(bw)
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return normalize_digit(bw, (x0, y0, x1 - x0, y1 - y0))


def prepare_image(gray, is_photo):
    """MADBase images are already 28x28 and clean: keep them as they are.
    Only raw photos go through the full preprocessing."""
    if not is_photo and gray.shape == (IMG_SIZE, IMG_SIZE):
        return gray
    return preprocess_photo(gray)


# ----------------------------------------------------------------------
# Dataset organisation
# ----------------------------------------------------------------------
def writer_id(path, source):
    stem = path.stem
    if source == STUDENT_SRC:
        m = STUDENT_WRITER.match(stem)
        return f"{source}:p{int(m.group(1))}" if m else f"{source}:{stem}"
    m = MADBASE_WRITER.search(stem)
    return f"{source}:w{int(m.group(1))}" if m else f"{source}:{stem}"


def collect_samples(src_dirs):
    samples = []
    for src in map(Path, src_dirs):
        if not src.is_dir():
            raise SystemExit(f"[error] folder not found: {src}")
        for f in sorted(src.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
                continue
            label = None
            # 1) custom_dataset: the folder name is the digit (0..9)
            if f.parent.name.strip().isdigit() and int(f.parent.name) < 10:
                label = int(f.parent.name)
            # 2) MADBase: the digit is in the file name
            else:
                m = MADBASE_DIGIT.search(f.stem)
                if m:
                    label = int(m.group(1))
            if label is None:
                print(f"[skip] cannot find label: {f}")
                continue
            samples.append(Sample(
                path=f, label=label, source=src.name,
                writer=writer_id(f, src.name),
                is_photo=(src.name == STUDENT_SRC),
            ))
    return samples


def dedupe_photos(samples):
    """Drop student photos that are byte-identical (same photo saved twice).
    MADBase is left alone: some of its digits are naturally identical across writers."""
    seen, out = {}, []
    for s in samples:
        if not s.is_photo:
            out.append(s)
            continue
        h = hashlib.md5(s.path.read_bytes()).hexdigest()
        if h in seen:
            print(f"[dup] {s.path} == {seen[h]}")
            continue
        seen[h] = s.path
        out.append(s)
    return out


def pick_student_test_writers(samples, n_writers, seed):
    """Hold out whole student writers (all their digits) as test."""
    writers = sorted({s.writer for s in samples if s.source == STUDENT_SRC})
    random.Random(seed).shuffle(writers)
    chosen = set(writers[:n_writers])
    held = [s for s in samples if s.writer in chosen]
    rest = [s for s in samples if s.writer not in chosen]
    return held, rest, sorted(chosen)


def split_by_writer(samples, val_ratio, test_ratio, seed):
    """Every writer goes to ONE split only, so nobody is seen in train and test."""
    writers = sorted({s.writer for s in samples})
    random.Random(seed).shuffle(writers)
    n = len(writers)
    n_test = round(n * test_ratio)
    n_val = round(n * val_ratio)
    test_w = set(writers[:n_test])
    val_w = set(writers[n_test:n_test + n_val])

    out = {"train": [], "val": [], "test": []}
    for s in samples:
        if s.writer in test_w:
            out["test"].append(s)
        elif s.writer in val_w:
            out["val"].append(s)
        else:
            out["train"].append(s)
    return out


def check_no_writer_overlap(splits):
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            wa = {s.writer for s in splits[a]}
            wb = {s.writer for s in splits[b]}
            common = wa & wb
            if common:
                raise SystemExit(f"[error] writers in both {a} and {b}: {sorted(common)[:5]}")


def save_preview(out, preview):
    """Grid: one row per digit (5 MADBase | 5 student), to check labels by eye."""
    rows = []
    for d in range(10):
        imgs = preview[d]["mad"] + preview[d]["stu"]
        row = np.full((IMG_SIZE, 10 * (IMG_SIZE + 2)), 128, np.uint8)
        for j, img in enumerate(imgs):
            row[:, j * (IMG_SIZE + 2):j * (IMG_SIZE + 2) + IMG_SIZE] = img
        rows.append(row)
    grid = np.vstack(rows)
    cv2.imwrite(str(out / "preview_train.png"),
                cv2.resize(grid, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))


def run_prepare(args):
    if not (0 <= args.val_ratio < 1 and 0 <= args.test_ratio < 1
            and args.val_ratio + args.test_ratio < 1):
        raise SystemExit("[error] val_ratio and test_ratio must be >= 0 and sum to less than 1")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)  # امسح النتائج القديمة عشان مايتحسبش فيها صور قديمة

    pool = dedupe_photos(collect_samples(args.train_src))
    official_test = collect_samples(args.test_src) if args.test_src else []

    held, pool, held_writers = [], pool, []
    if args.student_test_writers > 0:
        held, pool, held_writers = pick_student_test_writers(
            pool, args.student_test_writers, args.seed)

    # Official MADBase test is used as-is; split only when no official test is given.
    test_ratio = 0.0 if official_test else args.test_ratio
    parts = split_by_writer(pool, args.val_ratio, test_ratio, args.seed)
    parts["test"] = parts["test"] + official_test + held
    check_no_writer_overlap(parts)

    print(f"train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}")

    rows, skipped = [], []
    preview = {d: {"mad": [], "stu": []} for d in range(10)}
    for split in ("train", "val", "test"):
        for i, s in enumerate(parts[split]):
            try:
                gray = load_gray(s.path)
            except Exception as e:
                skipped.append((str(s.path), str(e)))
                continue
            img = prepare_image(gray, s.is_photo)
            if img is None:
                skipped.append((str(s.path), "no ink found"))
                continue

            dst_dir = out / split / str(s.label)
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{s.source}_{i:05d}.png"
            cv2.imwrite(str(dst), img)
            rows.append((split, s.label, s.source, s.writer, dst.relative_to(out).as_posix()))
            key = "stu" if s.is_photo else "mad"
            if split == "train" and len(preview[s.label][key]) < 5:
                preview[s.label][key].append(img)

    save_preview(out, preview)

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "arabic_digit", "source", "writer", "path"])
        for split, label, source, writer, rel in rows:
            w.writerow([split, label, ARABIC_INDIC[label], source, writer, rel])

    counts = {s: {str(d): 0 for d in range(10)} for s in ("train", "val", "test")}
    for split, label, _, _, _ in rows:
        counts[split][str(label)] += 1

    meta = {
        "img_size": IMG_SIZE,
        "format": "grayscale PNG, black digit on white background (MADBase style)",
        "class_map": {str(i): ARABIC_INDIC[i] for i in range(10)},
        "split_seed": args.seed,
        "train_sources": args.train_src,
        "test_sources": args.test_src,
        "student_test_writers": held_writers,
        "writers": {s: len({r[3] for r in rows if r[0] == s}) for s in ("train", "val", "test")},
        "counts": counts,
        "skipped": skipped,
    }
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("done ->", out)
    for s in ("train", "val", "test"):
        print(f"  {s:5s}: {sum(counts[s].values())} images")
    if skipped:
        print(f"  skipped: {len(skipped)} (see meta.json)")


def main(argv=None):
    p = argparse.ArgumentParser(description="Arabic-Indic digit preprocessing")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("prepare", help="build the train/val/test digit dataset")
    pr.add_argument("--train_src", nargs="+", required=True,
                    help="folders with MADBase train + student crops (custom_dataset)")
    pr.add_argument("--test_src", nargs="*", default=[],
                    help="official test folders (MADBase test). If empty, test is split by writer")
    pr.add_argument("--out", default="data/processed")
    pr.add_argument("--val_ratio", type=float, default=0.15)
    pr.add_argument("--test_ratio", type=float, default=0.15,
                    help="used only when --test_src is empty")
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--student_test_writers", type=int, default=4,
                    help="how many student writers to hold out entirely as test")
    pr.set_defaults(func=run_prepare)

    args = p.parse_args(argv)
    args.func(args)
