<div dir="rtl">

# Real-Time AR Word Search Solver

تطبيق يرى ورقة Word Search بالكاميرا أو في فيديو أو في مجلد صور، ويقرأ حروفها، ويرسم خطاً ملوّناً فوق كل كلمة يجدها. يعتمد على OpenCV وNumPy فقط، دون أي Machine Learning أو OCR.

## التثبيت

يلزم Python 3.9 أو أحدث.

</div>

```bash
pip install -r requirements.txt
```

<div dir="rtl">

## التشغيل

نفّذوا الأوامر من داخل مجلد المشروع (المجلد الذي فيه هذا الملف).

</div>

```bash
# كاميرا حية
python -m ar_wordsearch --source 0 --words data/examples/words.txt

# ملف فيديو من أي مكان
python -m ar_wordsearch --source "C:/Users/me/Desktop/clip.mp4" --words words.txt

# مجلد صور من أي مكان
python -m ar_wordsearch --source "C:/Users/me/Desktop/photos" --words words.txt

# صورة واحدة
python -m ar_wordsearch --source data/examples/example_2.jpg --words data/examples/words.txt
```

<div dir="rtl">

### ماذا يحدث في كل حالة؟

| المصدر | العرض | ما يُحفظ في `output/` |
|---|---|---|
| كاميرا | مباشر | لا شيء، إلا مع `--record` أو مفتاح `s` |
| فيديو | يُعرض محلولاً أثناء المعالجة | `<الاسم>_solved.mp4` و`<الاسم>_results.json` |
| مجلد صور | صورة محلولة، وأي مفتاح ينقل إلى التالية (`b` للسابقة) | صورة محلولة لكل صورة، و`results.json` |

- **الفيديو:** mp4 وavi وmov وmkv وwebm وغيرها، بأي دقة، أفقي أو عمودي. إذا كان الفيديو قصيراً جداً أو لم تثبت فيه الورقة، يحاول البرنامج حل أوضح الـ Frames كصور.
- **الصور:** jpg وpng وbmp وwebp وtiff، ومعها المجلدات الفرعية. لا تُقرأ صور HEIC من iPhone، فحوّلوها إلى JPG أولاً.
- **قائمة الكلمات في مجلد الصور:** يستعمل البرنامج ملف `<اسم الصورة>.txt` إن وُجد بجانب الصورة، ثم الملف المعطى في `--words`، ثم `words.txt` داخل المجلد. هكذا يمكن أن تكون لكل صورة قائمتها.
- الأسماء العربية للملفات والمجلدات مدعومة.

### المفاتيح

| المفتاح | العمل |
|---|---|
| `q` أو Esc | خروج |
| `p` أو Space | إيقاف مؤقت |
| `s` | حفظ Snapshot (الصورة الأصلية والمحلولة) |
| `r` | Reset |
| `d` | Debug Mode |
| `m` | عكس الصورة أفقياً |
| `n` | المسار البديل التالي (مع `--free-path`) |

### الخيارات

| الخيار | المعنى |
|---|---|
| `--mirror` | للكاميرات التي تعطي صورة معكوسة |
| `--debug` | يعرض الزوايا والحروف المقروءة وزمن كل مرحلة |
| `--record` | يسجّل فيديو الكاميرا المحلول |
| `--no-save` | عرض فقط دون حفظ |
| `--no-display` | معالجة وحفظ دون نافذة |
| `--out DIR` | مجلد النتائج (الافتراضي `output`) |
| `--lang ar` | شبكة حروف عربية (B1) |
| `--free-path` | كلمات منعطفة (B2) |

## جرّبوا بسرعة

</div>

```bash
python -m ar_wordsearch --source data/samples/demo_simulated.mp4 --words data/samples/words.txt
python -m ar_wordsearch --source data/examples
python -m ar_wordsearch --source data/print/bent_paths_10x10.png --free-path
python -m ar_wordsearch --source data/print/arabic_10x10.png --lang ar
```

<div dir="rtl">

في `data/print/` أوراق PDF جاهزة للطباعة، ومع كل ورقة ملف كلماتها.

## البنية

| الملف | المهمة |
|---|---|
| `ar_wordsearch/video.py` | T1: مصدر واحد للكاميرا والفيديو والصور، وقياس الزمن |
| `ar_wordsearch/preprocess.py` | T1: الفلاتر والـ Threshold وBackground Normalization |
| `ar_wordsearch/grid.py` | T2: كشف الشبكة والـ Homography وعدّ الصفوف والأعمدة والجيران |
| `ar_wordsearch/letters.py` | T3: قراءة الحروف |
| `ar_wordsearch/search.py` | T3: البحث الدقيق والمتسامح واختيار الاتجاه |
| `ar_wordsearch/tracking.py` | T4: التتبّع والـ Occlusion والـ Voting والـ Smoothing |
| `ar_wordsearch/engine.py` | T4: الـ State Machine |
| `ar_wordsearch/overlay.py` | T5: رسم الخطوط وشريط الحالة |
| `ar_wordsearch/app.py` | T5: النافذة والمفاتيح والحفظ |
| `ar_wordsearch/scratch/` | T6: الخوارزميات بـ NumPy فقط |
| `ar_wordsearch/arabic.py` | B1: الحروف العربية |
| `ar_wordsearch/freepath.py` | B2: الكلمات المنعطفة |
| `experiments/` و`results/` | التجارب ونتائجها JSON وCSV |
| `tests/` | Unit Tests |
| `tools/` | توليد الأوراق والفيديو المحاكى والـ Templates |
| `docs/` | شرح الكود للمناقشة، وأجوبة T6، والتقرير |

## الاختبارات والتجارب

</div>

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python experiments/exp_filters.py      # T1
python experiments/exp_limits.py       # T2, T4
python experiments/exp_letters.py      # T3
python experiments/exp_video.py        # T4, T5
python experiments/exp_scratch.py      # T6
python experiments/exp_bonus.py        # B1, B2
python experiments/exp_snapshots.py data/snapshots   # على صوركم الحقيقية
```

<div dir="rtl">

تستعمل التجارب خطوطاً من Linux. إذا لم يوجد خط على جهازكم يُستعمل Arial بدلاً منه، فتتغيّر الأرقام قليلاً.

## مشاكل شائعة

- **لا تفتح الكاميرا:** جرّبوا `--source 1`، وأغلقوا البرامج التي تستعمل الكاميرا.
- **تظهر رسالة MIRRORED PICTURE:** اضغطوا `m` أو استعملوا `--mirror`.
- **تبقى الحالة SEARCH:** يجب أن تظهر زوايا الإطار الأسود الأربع كلها داخل الصورة.
- **خط غير مألوف يُقرأ بأخطاء:** أضيفوه إلى الـ Templates (يلزم Pillow): `python tools/build_templates.py C:/Windows/Fonts/verdanab.ttf`

</div>
