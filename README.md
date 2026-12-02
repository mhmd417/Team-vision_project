# Person 4 – Transfer Learning (ResNet18 / MobileNetV2)

تعديل موديل جاهز (ImageNet) عشان يتعرف على الأرقام العربية ٠–٩، وبيتدرب على نفس الداتا بتاعة الـ Custom CNN عشان المقارنة تبقى عادلة.

## الملفات
| الملف | وظيفته |
|---|---|
| `tl_model.py` | بناء الموديل + الـ transforms + حفظ/تحميل + كلاس `DigitClassifier` (ده اللي Person 3 و Person 5 يستخدموه) |
| `train_transfer.py` | التدريب والتقييم وحفظ النتايج |
| `predict.py` | تجربة سريعة على صورة رقم واحد |
| `transfer_learning_colab.ipynb` | نوتبوك جاهز لـ Google Colab |
| `requirements.txt` | المكتبات |

## شكل الداتا المطلوب (لازم Person 1 يلتزم بيه)
```
data/
  train/0 … train/9
  val/0   … val/9
  test/0  … test/9
```
- اسم الفولدر = الرقم (`0`–`9`) بالظبط، والكود بيرفض أي أسماء تانية.
- الصورة أي حجم (الكود بيعمل Resize)، Grayscale أو RGB (الكود بيحوّلها).
- **الأهم:** نفس اللون في كل الداتا والـ pipeline: يا رقم أبيض على خلفية سودا (زي MADBase) يا العكس. الموديل مش بيقلب الألوان. الكود بيكتشف الخلفية أوتوماتيك للـ augmentation بس.

## التشغيل
```bash
pip install -r requirements.txt

# 1) اختبار سريع (من غير داتا ولا إنترنت) – لازم يطبع SMOKE TEST PASSED
python train_transfer.py --smoke-test

# 2) التدريب
python train_transfer.py --data-dir data --arch resnet18     --out-dir runs/resnet18
python train_transfer.py --data-dir data --arch mobilenet_v2 --out-dir runs/mobilenet_v2
```
(أول مرة بينزّل أوزان ImageNet تلقائي، فلازم إنترنت – Colab مفيهاش مشكلة.)

### بيعمل إيه في التدريب (على مرحلتين)
1. **Head only** (3 epochs): الـ backbone متجمّد وبنتدرب بس على الطبقة الأخيرة الجديدة (10 outputs).
2. **Fine-tuning** (12 epochs): نفك كل الطبقات ونكمل بـ learning rate أقل (`1e-4`) مع Cosine scheduler.

- الـ input: 3 قنوات، حجم `64×64` (قابل للتغيير بـ `--img-size`)، Normalization بتاع ImageNet.
- Augmentation خفيف (دوران ±10°، إزاحة، تكبير/تصغير). **من غير Flip** لأن قلب الرقم بيغيّر معناه.
- الموديل المحفوظ هو أحسن epoch على الـ **Validation**، والـ Test بيتقاس مرة واحدة في الآخر.

## المخرجات (جوه `--out-dir`)
| الملف | محتواه |
|---|---|
| `best_model.pt` | الموديل (+ الـ arch وحجم الصورة وأسماء الكلاسات) |
| `metrics.json` | Test accuracy/loss، دقة كل رقم، وقت التدريب، حجم الموديل (MB)، عدد الـ parameters، زمن الـ Inference لرقم واحد (CPU/GPU) |
| `history.json` | Loss/Accuracy لكل epoch |
| `training_curves.png` | رسم Loss و Accuracy (Train vs Val) |
| `confusion_matrix.png` | Confusion matrix على الـ Test |

دي بالظبط مقاييس المقارنة المطلوبة في Phase 3 (Accuracy, Loss, Training time, Model size, Inference time).

## الدمج مع باقي المشروع
```python
from tl_model import DigitClassifier

clf = DigitClassifier("runs/resnet18/best_model.pt")   # CPU أو GPU أوتوماتيك

# crops = قايمة صور الأرقام بعد الـ segmentation، بالترتيب الصح
# (numpy uint8 من OpenCV: Grayscale أو BGR، أو PIL Image)
digits, confs = clf.predict_batch(crops)
number = "".join(map(str, digits))
```
- **Person 3 (Pipeline):** استبدل استدعاء الـ Custom CNN بـ `clf.predict_batch(crops)`. الـ crops لازم تطلع بنفس تحضير الداتا (نفس لون الخلفية).
- **Person 5 (App):** حمّل الاتنين مرة واحدة (`@st.cache_resource` في Streamlit) واعمل selectbox للاختيار بينهم.
- **Person 2:** لازم الـ Custom CNN يتقيّم على نفس فولدر `test/` ونفس تقسيم الداتا.
