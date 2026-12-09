# Arabic-Indic Digit Recognition

مشروع كامل للتعرف على الأرقام العربية الهندية المكتوبة بخط اليد، ومقارنة نموذج CNN مخصص مع نماذج Transfer Learning المبنية على ResNet18 وMobileNetV2.

## النماذج

- **Custom CNN:** مدرّب من الصفر ويحمل `28x28` grayscale.
- **ResNet18:** ImageNet pretrained وخاصية Fine-tuning.
- **MobileNetV2:** ImageNet pretrained وخاصية Fine-tuning.

## المتطلبات

```bash
pip install -r requirements.txt
```

يتطلب تدريب نماذج التعلّم بالنقل اتصالًا بالإنترنت عند أول تحميل لأوزان ImageNet.

## تجهيز البيانات

المشروع يتوقع إعداد MADBase وبيانات الطلاب بالشكل الآتي:

```text
Arabic_digits/
  madbase/
  custom_dataset/
    0/ ... 9/
```

استخدم الأمر التالي لتوليد مجموعات التدريب والتحقق والاختبار:

```bash
python Arabic_digits/src/prepare_dataset.py prepare \
  --train_src Arabic_digits/madbase/MAHDBase_TrainingSet \
              Arabic_digits/custom_dataset \
  --test_src Arabic_digits/madbase/MAHDBase_TestingSet \
  --out Arabic_digits/data/processed \
  --seed 42
```

يقسم إعداد البيانات حسب الكاتب لمنع تسرب العينات بين المجموعات، ويولد:

- `manifest.csv`
- `meta.json`
- `preview_train.png`
- مجلدات `train/`, `val/`, و`test/`

مثال على اختيار بيانات الاختبار الرسمية من MADBase فقط موضح أعلاه. عند عدم تمرير `--test_src`، يتم إنشاء مجموعة الاختبار عن طريق تقسيم الكُتّاب حسب النسبة المحددة بـ `--test_ratio`.

## تدريب النماذج

### تدريب Custom CNN

استخدم دفتر `Custom_CNN.ipynb` أو الموديل الموجود في `cnn_model.py` بعد تجهيز البيانات.

احفظ ناتج التدريب في:

```text
best_cnn.pth
cnn_metrics.json
history.csv
cnn_confusion_matrix.png
cnn_curves.png
```

### تدريب ResNet18

```bash
python train_transfer.py \
  --data-dir Arabic_digits/data/processed \
  --arch resnet18 \
  --out-dir runs/resnet18
```

### تدريب MobileNetV2

```bash
python train_transfer.py \
  --data-dir Arabic_digits/data/processed \
  --arch mobilenet_v2 \
  --out-dir runs/mobilenet_v2
```

تتدرّب النماذج على مرحلتين: تدريب رأس التصنيف فقط، ثم Fine-tuning للشبكة كاملة بمعدل تعلم أصغر. بعد التدريب يحفظ كل نموذج:

- `best_model.pt`
- `metrics.json`
- `history.json`
- `training_curves.png`
- `confusion_matrix.png`

اختبار سريع لا يحتاج إنترنت:

```bash
python train_transfer.py --smoke-test
```

## تشغيل واجهة المقارنة

بعد تدريب النماذج وتشغيل نقطة الإيقاف الخاصة بـ CNN:

```bash
streamlit run app.py
```

تتيح الواجهة:

- التنبؤ برقم واحد أو رقم متعدد.
- مقارنة النماذج الثلاثة.
- عرض الثقة ووقت الاستنتاج.
- عرض مقاييس التدريب وConfusion Matrix.
- تنزيل نتائج التنبؤ بصيغة CSV.

إذا كان checkpoint ناقصًا، يعرض التطبيق تحذيرًا عند الوضع العادي. يمكن تفعيل نماذج Demo في الشريط الجانبي لأغراض واجهة المستخدم فقط، ولا ينبغي استخدامها في التقرير العلمي.

## تشغيل خط التعرّف في سطر الأوامر

رقم واحد:

```bash
python recognition_pipeline.py image.png --mode single
```

عدد متعدد الأرقام:

```bash
python recognition_pipeline.py image.png --mode multi \
  --json-output result.json \
  --image-output annotated.png
```

لتجربة نموذج التعلّم بالنقل:

```bash
python predict.py \
  --checkpoint runs/resnet18/best_model.pt \
  --image digit.png
```

## الاختبارات

```bash
python -m unittest test_recognition_pipeline.py -v
```

يجب تنفيذ الاختبارات بعد تثبيت المكتبات. الاختبارات تستخدم نموذجًا وهميًا لسلامة خط المعالجة ولا تختبر جودة دقة النماذج المدربة.

## ترتيب المقارنة العلمي

لإجراء مقارنة عادلة:

1. استخدم نفس مجلد `test/` لكل النماذج.
2. استخدم نفس البذرة وتقسيم البيانات حسب الكاتب.
3. قيّم مجموعة الاختبار مرة واحدة فقط بعد الانتهاء من التدريب والاختيار بواسطة مجموعة التحقق.
4. قارن Accuracy وLoss وTraining time وModel size وInference time وPer-class metrics.
5. أرفق confusion matrix لكل نموذج ولا تقارن مع أرقام من تقسيمات أو مصادر مختلفة.

## ملاحظات المعالجة المسبقة

يُستخدم النموذج الخطي لقياسات المشروع في ظل الصورة grayscale بحجم `28x28`، بينما نماذج ResNet18 وMobileNetV2 تستخدم 3 قنوات و`64x64` افتراضيًا مع توحيد ImageNet. يجب ألا تتغير طريقة تجهيز صورة الاستنتاج عن طريقة تجهيز صور التدريب.
