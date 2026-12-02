"""
Person 5 - Application & Results
Arabic-Indic digit recognition: Custom CNN vs Transfer Learning (ResNet18 / MobileNetV2).

Put this file in the ROOT of the repo (next to cnn_model.py and tl_model.py):
    streamlit run app.py
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Arabic_digits" / "src"))

# The project's shared preprocessing (same code that built the training data)
import prepare_dataset as prep  # noqa: E402

ARABIC_INDIC = prep.ARABIC_INDIC

# ----------------------------------------------------------------------------
# CONFIG - paths relative to the repo root
# ----------------------------------------------------------------------------
MODELS = {
    "Custom CNN": dict(kind="cnn", ckpt="best_cnn.pth", run_dir="."),
    "ResNet18 (Transfer)": dict(kind="tl", ckpt="runs/resnet18/best_model.pt", run_dir="runs/resnet18"),
    "MobileNetV2 (Transfer)": dict(kind="tl", ckpt="runs/mobilenet_v2/best_model.pt", run_dir="runs/mobilenet_v2"),
}


# ----------------------------------------------------------------------------
# Model adapters: every adapter exposes predict_proba(crops) -> (N, 10) array
# ordered by digit 0..9. Crops are 28x28 uint8, black digit on white.
# ----------------------------------------------------------------------------
class CNNAdapter:
    def __init__(self, ckpt):
        import torch
        from cnn_model import load_cnn

        self.torch = torch
        self.model = load_cnn(str(ckpt))
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def predict_proba(self, crops):
        from cnn_model import IMG_SIZE, preprocess_for_cnn

        xs = [preprocess_for_cnn(c if c.shape == (IMG_SIZE, IMG_SIZE)
                                 else cv2.resize(c, (IMG_SIZE, IMG_SIZE))) for c in crops]
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(self.torch.cat(xs)), dim=1)
        return p.cpu().numpy()


class TLAdapter:
    def __init__(self, ckpt):
        import torch
        from tl_model import DigitClassifier  # Person 4

        self.torch = torch
        self.clf = DigitClassifier(str(ckpt))
        self.num_params = sum(p.numel() for p in self.clf.model.parameters())

    def predict_proba(self, crops):
        clf, torch = self.clf, self.torch
        x = torch.stack([clf.tf(clf._to_pil(c)) for c in crops]).to(clf.device)
        with torch.no_grad():
            p = torch.softmax(clf.model(x), dim=1).cpu().numpy()
        out = np.zeros_like(p)
        for i, cn in enumerate(clf.class_names):  # class folder name == digit
            out[:, int(cn)] = p[:, i]
        return out


class DemoAdapter:
    """Random predictions - only for developing the UI when a checkpoint is missing."""
    num_params = None

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def predict_proba(self, crops):
        z = self.rng.normal(size=(len(crops), 10)) * 2
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


@st.cache_resource(show_spinner="Loading models...")
def load_model(name):
    cfg = MODELS[name]
    ckpt = ROOT / cfg["ckpt"]
    return (CNNAdapter if cfg["kind"] == "cnn" else TLAdapter)(ckpt)


def get_models(allow_demo):
    ok, notes = {}, []
    for i, (name, cfg) in enumerate(MODELS.items()):
        ckpt = ROOT / cfg["ckpt"]
        try:
            if not ckpt.exists():
                raise FileNotFoundError(f"checkpoint not found: {cfg['ckpt']}")
            ok[name] = load_model(name)
        except Exception as e:
            if allow_demo:
                ok[f"{name} [DEMO]"] = DemoAdapter(i)
            notes.append(f"**{name}**: {type(e).__name__}: {e}")
    return ok, notes


# ----------------------------------------------------------------------------
# Segmentation (project helpers from prepare_dataset.py)
# ----------------------------------------------------------------------------
def get_crops(gray, mode):
    """Returns (crops, boxes). Crops: 28x28 uint8, black digit on white (training format)."""
    if mode == "Single digit":
        img = prep.prepare_image(gray, is_photo=(gray.shape != (prep.IMG_SIZE, prep.IMG_SIZE)))
        return ([] if img is None else [img]), []
    bw = prep.binarize(gray)
    boxes = prep.find_digit_boxes(bw)
    return [prep.normalize_digit(bw, b) for b in boxes], boxes


def draw_boxes(gray, boxes):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    t = max(2, gray.shape[0] // 150)
    for i, (x, y, w, h) in enumerate(boxes, 1):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (230, 40, 40), t)
        cv2.putText(vis, str(i), (x, max(y - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, gray.shape[0] / 400), (230, 40, 40), t)
    return vis


def to_arabic(digits):
    return "".join(ARABIC_INDIC[d] for d in digits)


# ----------------------------------------------------------------------------
# Metrics (each teammate saved them in a different format -> normalise here)
# ----------------------------------------------------------------------------
def read_metrics(name):
    cfg = MODELS[name]
    d = ROOT / cfg["run_dir"]
    if cfg["kind"] == "cnn":
        f = d / "cnn_metrics.json"
        if not f.exists():
            return None
        m = json.loads(f.read_text())
        ta = m.get("test_all", {})
        ck = ROOT / cfg["ckpt"]
        return {
            "Test accuracy": ta.get("accuracy"),
            "Test loss": ta.get("loss"),
            "Test acc (MADBase)": m.get("test_madbase", {}).get("accuracy"),
            "Test acc (students)": m.get("test_students", {}).get("accuracy"),
            "Training time (s)": m.get("train_seconds"),
            "Model size (MB)": round(ck.stat().st_size / 1e6, 2) if ck.exists() else None,
            "Parameters": m.get("num_params"),
        }
    f = d / "metrics.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    return {
        "Test accuracy": m.get("test_acc"),
        "Test loss": m.get("test_loss"),
        "Best val acc": m.get("best_val_acc"),
        "Training time (s)": m.get("train_seconds"),
        "Model size (MB)": m.get("model_size_mb"),
        "Parameters": m.get("num_params"),
        "Inference ms/digit (CPU, from training)": m.get("inference_ms_per_digit_cpu"),
        "_per_class": m.get("per_class_acc"),
    }


def read_history(name):
    cfg = MODELS[name]
    d = ROOT / cfg["run_dir"]
    if cfg["kind"] == "cnn":
        f = d / "history.csv"
        return pd.read_csv(f) if f.exists() else None
    f = d / "history.json"
    return pd.DataFrame(json.loads(f.read_text())) if f.exists() else None


def run_benchmark(models, n=100):
    """Same protocol for every model: median ms to classify ONE 28x28 digit on this machine."""
    crop = [np.full((28, 28), 255, np.uint8)]
    out = {}
    for name, m in models.items():
        m.predict_proba(crop)  # warm-up
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            m.predict_proba(crop)
            ts.append((time.perf_counter() - t0) * 1000)
        out[name] = round(float(np.median(ts)), 2)
    return out


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Arabic Digit Recognition", layout="wide")
st.title("Arabic Digit Recognition - Custom CNN vs Transfer Learning")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Input type", ["Multi-digit number", "Single digit"])
    allow_demo = st.checkbox("Demo models for missing checkpoints", value=False,
                             help="Random predictions, for UI development only.")
    st.caption("Crops are always black digit on white, 28x28 - the same format as the training data.")

models, notes = get_models(allow_demo)
with st.sidebar:
    for n in notes:
        st.warning(n)
if any("[DEMO]" in n for n in models):
    st.warning("Some models are DEMO (random). Do not use these results in the report.")

tab_pred, tab_metrics = st.tabs(["Predict & Compare", "Training Metrics"])

# ----------------------------- Predict tab ----------------------------------
with tab_pred:
    if not models:
        st.error("No model could be loaded. Run the training scripts first or tick "
                 "'Demo models' in the sidebar.")
    else:
        chosen = st.multiselect("Models to run", list(models), default=list(models))

        src = st.radio("Image source", ["Upload", "Sample from Full_line"], horizontal=True)
        gray, label = None, None
        if src == "Upload":
            up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])
            if up:
                gray, label = np.array(Image.open(up).convert("L")), up.name
        else:
            samples = sorted((ROOT / "Arabic_digits" / "Full_line").glob("*.jp*g"),
                             key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0))
            if samples:
                s = st.selectbox("Sample", samples, format_func=lambda p: p.name)
                gray, label = cv2.imread(str(s), cv2.IMREAD_GRAYSCALE), s.name
            else:
                st.info("Arabic_digits/Full_line not found.")

        if gray is not None and chosen:
            crops, boxes = get_crops(gray, mode)
            if not crops:
                st.warning("No digits found in the image.")
            else:
                c1, c2 = st.columns([2, 3])
                c1.image(draw_boxes(gray, boxes) if boxes else gray, caption=label)
                with c2:
                    st.subheader(f"Segmented digits ({len(crops)})")
                    row = st.columns(min(len(crops), 10))
                    for i, c in enumerate(crops[:10]):
                        row[i].image(c, caption=str(i + 1), width=60)
                    if len(crops) > 10:
                        st.caption(f"... showing the first 10 of {len(crops)}")

                truth = st.text_input("True number (optional, Latin digits - to check correctness)")

                probs, rows = {}, []
                for name in chosen:
                    t0 = time.perf_counter()
                    p = models[name].predict_proba(crops)
                    ms = (time.perf_counter() - t0) * 1000
                    probs[name] = p
                    d, c = p.argmax(1), p.max(1)
                    r = {"Model": name, "Number": "".join(map(str, d)),
                         "Arabic": to_arabic(d), "Avg conf": float(c.mean()),
                         "Min conf": float(c.min()), "Time (ms)": round(ms, 1)}
                    if truth.strip().isdigit() and len(truth.strip()) == len(d):
                        r["Correct digits"] = int(sum(int(a) == b for a, b in zip(truth.strip(), d)))
                    rows.append(r)
                res = pd.DataFrame(rows)

                st.subheader("Predicted number")
                cols = st.columns(len(rows))
                for col, r in zip(cols, rows):
                    col.metric(r["Model"], f"{r['Arabic']}  ({r['Number']})",
                               f"{r['Avg conf']:.1%} avg confidence", delta_color="off")
                if len(rows) > 1:
                    if res["Number"].nunique() == 1:
                        st.success("All models agree.")
                    else:
                        st.warning("Models disagree - see the per-digit table.")
                if truth.strip() and "Correct digits" not in res:
                    st.caption("The true number must have the same length as the detected digits "
                               "(check the segmentation boxes).")

                st.subheader("Per-digit predictions")
                tbl = pd.DataFrame({"Pos": range(1, len(crops) + 1)})
                for name, p in probs.items():
                    tbl[f"{name}"] = p.argmax(1)
                    tbl[f"{name} conf"] = p.max(1).round(3)
                if len(probs) > 1:
                    tbl["Agree"] = tbl[[n for n in probs]].nunique(axis=1) == 1
                st.dataframe(tbl, hide_index=True)

                g1, g2 = st.columns(2)
                long = pd.DataFrame([{"Pos": i + 1, "Model": n, "Confidence": float(p.max(1)[i])}
                                     for n, p in probs.items() for i in range(len(crops))])
                g1.plotly_chart(px.bar(long, x="Pos", y="Confidence", color="Model", barmode="group",
                                       range_y=[0, 1], title="Confidence per digit"))
                g2.plotly_chart(px.bar(res, x="Model", y="Time (ms)", color="Model",
                                       title="Inference time for this image"))

                pos = st.slider("Inspect digit position", 1, len(crops), 1) if len(crops) > 1 else 1
                pl = pd.DataFrame([{"Digit": str(k), "Model": n, "Probability": float(p[pos - 1][k])}
                                   for n, p in probs.items() for k in range(10)])
                st.plotly_chart(px.bar(pl, x="Digit", y="Probability", color="Model", barmode="group",
                                       range_y=[0, 1], title=f"Class probabilities - digit #{pos}"))

                st.download_button("Download results (CSV)", res.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv")

# ----------------------------- Metrics tab ----------------------------------
with tab_metrics:
    all_m = {n: read_metrics(n) for n in MODELS}
    found = {n: m for n, m in all_m.items() if m}
    for n, m in all_m.items():
        if m is None:
            st.info(f"{n}: no metrics file yet (train it first: see {MODELS[n]['run_dir']}).")

    if found:
        table = pd.DataFrame({n: {k: v for k, v in m.items() if not k.startswith("_")}
                              for n, m in found.items()}).T
        # fill parameter counts for models that are loaded but did not log them
        for n in table.index:
            if "Parameters" in table and pd.isna(table.loc[n, "Parameters"]) and n in models:
                table.loc[n, "Parameters"] = getattr(models[n], "num_params", None)

        st.subheader("Live inference benchmark (same protocol for every model)")
        if st.button("Run benchmark (single 28x28 digit, median of 100 runs)", disabled=not models):
            st.session_state["bench"] = run_benchmark(models)
        if "bench" in st.session_state:
            bench = st.session_state["bench"]
            table["Inference ms/digit (live)"] = pd.Series(
                {k: v for k, v in bench.items() if k in table.index})

        st.subheader("Comparison table")
        st.dataframe(table.dropna(axis=1, how="all").T)

        num = table.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        picks = st.multiselect("Metrics to chart", list(num.columns),
                               default=[c for c in ["Test accuracy", "Test loss", "Model size (MB)",
                                                    "Training time (s)"] if c in num.columns])
        cols = st.columns(2)
        for i, m in enumerate(picks):
            d = num[[m]].dropna().reset_index(names="Model")
            cols[i % 2].plotly_chart(px.bar(d, x="Model", y=m, color="Model", title=m))

        pc = {n: m["_per_class"] for n, m in found.items() if m.get("_per_class")}
        if pc:
            long = pd.DataFrame([{"Digit": k, "Model": n, "Accuracy": v}
                                 for n, d in pc.items() for k, v in d.items() if v is not None])
            st.plotly_chart(px.bar(long, x="Digit", y="Accuracy", color="Model", barmode="group",
                                   title="Per-digit test accuracy (transfer learning models)"))
            st.caption("The Custom CNN did not save per-digit accuracy - only its confusion matrix image.")

    hist = {n: read_history(n) for n in MODELS}
    hist = {n: h for n, h in hist.items() if h is not None}
    if hist:
        st.subheader("Training curves (validation)")
        allh = pd.concat([h.assign(Model=n) for n, h in hist.items()], ignore_index=True)
        a, b = st.columns(2)
        a.plotly_chart(px.line(allh, x="epoch", y="val_acc", color="Model", title="Validation accuracy"))
        b.plotly_chart(px.line(allh, x="epoch", y="val_loss", color="Model", title="Validation loss"))

    st.subheader("Confusion matrices & saved curves")
    imgs = {
        "Custom CNN": ["cnn_confusion_matrix.png", "cnn_curves.png"],
        "ResNet18 (Transfer)": ["runs/resnet18/confusion_matrix.png", "runs/resnet18/training_curves.png"],
        "MobileNetV2 (Transfer)": ["runs/mobilenet_v2/confusion_matrix.png", "runs/mobilenet_v2/training_curves.png"],
    }
    for n, files in imgs.items():
        existing = [ROOT / f for f in files if (ROOT / f).exists()]
        if existing:
            with st.expander(n):
                for col, f in zip(st.columns(len(existing)), existing):
                    col.image(str(f), caption=f.name)
