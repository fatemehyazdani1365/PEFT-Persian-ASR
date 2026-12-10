# PEFT-Persian-ASR — تبدیل گفتار به متن فارسی با Whisper و LoRA

<div align="center">

**Fine-tuning پارامتر-بهینه (PEFT) مدل Whisper روی دیتاست Neyshekar برای تبدیل گفتار به متن (ASR) فارسی**

</div>

---

## ۱. معرفی پروژه (Project Overview)

این پروژه، مدل زبانی-صوتی پایه [openai/whisper-small](https://huggingface.co/openai/whisper-small) را با تکنیک **LoRA** (از خانواده Parameter-Efficient Fine-Tuning) روی دیتاست گفتار فارسی **Neyshekar** آموزش می‌دهد تا خطای تبدیل گفتار به متن فارسی کاهش یابد.

**مسئله چیست و چه کاربرد عملی در ایران دارد؟**
مدل‌های ASR عمومی روی فارسی — به‌ویژه در لحن محاوره‌ای و اصطلاحات بومی — خطای بالایی دارند. سناریوهای کاربردی واقعی در ایران شامل:

- **مراکز تماس (کال‌سنتر):** تبدیل خودکار مکالمات اپراتور با مشتری به متن برای پایش کیفیت، گزارش‌گیری و آموزش مدل‌های پاسخ‌گویی
- **جلسات و ادارات:** تولید صورت‌جلسه خودکار از ضبط جلسات سازمانی
- **حوزه پزشکی:** دیکته‌شدن گزارش‌های پزشکی توسط پزشکان به‌جای تایپ دستی

چرا PEFT/LoRA؟ به‌جای به‌روزرسانی تمام ~242 میلیون پارامتر Whisper-small، فقط بلوک‌های کم‌رتبه (Low-Rank) به بلوک‌های attention اضافه می‌شوند؛ نتیجه: آموزش سریع‌تر، مصرف حافظه کمتر (قابل اجرا روی Colab T4)، و ذخیره adapter سبک به‌جای کل مدل.

## ۲. دیتاست (Dataset)

| ویژگی | مقدار |
|---|---|
| نام | [Neyshekar](https://github.com/amirivojdan/neyshekar) v6.0 |
| لینک دانلود (Zenodo) | https://doi.org/10.5281/zenodo.18073632 |
| بارگذاری مستقیم (Hugging Face) | `shekar-ai/Neyshekar` |
| تعداد کل رکورد | 62,279 کلیپ (~99 ساعت) |
| گوینده‌ها | 190 (33,735 کلیپ زن / 28,076 کلیپ مرد) |
| نمونه‌های محاوره‌ای | 15,222 (24.44%) |
| لایسنس | CC0 1.0 (مالکیت عمومی) |

**تقسیم‌بندی رسمی** (speaker-disjoint: هیچ گوینده‌ای در دو split مشترک نیست):

| Split | تعداد | ساعت | گوینده‌ها |
|---|---|---|---|
| train | 58,244 | 91.99 | 134 |
| validation | 1,886 | 3.14 | 26 |
| test | 2,149 | 3.88 | 30 |

**آماده‌سازی و پاک‌سازی (فاز اول):**
1. بارگذاری مستقیم از Hugging Face با `datasets` (نیازی به دانلود 270GB Zenodo نیست)
2. نرمال‌سازی متن فارسی: تبدیل حروف عربی (ي→ی، ك→ک)، حذف اعراب، تبدیل اعداد فارسی، حذف نیم‌فاصله
3. فیلتر کلیپ‌ها: طول بین ۱ تا ۲۰ ثانیه (مطابق پروتکل مقاله Neyshekar) و حذف متن‌های خالی
4. تبدیل صوت به 16kHz مونو (استاندارد Whisper)
5. ثبت آمار نهایی در `assets/data_stats.json` (اسکریپت: `scripts/prepare_data.py`)

**چالش‌های داده:** کلیپ‌های خیلی کوتاه (کمتر از ۱ ثانیه) برای آموزش نویز ایجاد می‌کنند؛ تفاوت املایی رسمی/محاوره («می‌روم» در برابر «میرم») باعث می‌شود WER خام گمراه‌کننده باشد — برای همین نرمال‌سازی متن پیش از محاسبه متریک انجام می‌شود.

## ۳. نصب و اجرا (Installation & Usage)

```bash
# پیش‌نیاز سیستمی: ffmpeg
git clone https://github.com/fatemehyazdani1365/PEFT-Persian-ASR.git
cd PEFT-Persian-ASR
pip install -r requirements.txt

# مرحله ۱: آماده‌سازی داده (بدون GPU)
python scripts/prepare_data.py --config configs/config.yaml

# مرحله ۲: آموزش LoRA (نیازمند GPU؛ روی Colab T4 چند ساعت طول می‌کشد)
python scripts/train.py --config configs/config.yaml --run-name exp1
# اجرای دوم برای مقایسه تنظیمات:
python scripts/train.py --config configs/config.yaml \
    --lora-r 32 --lora-alpha 64 --lr 3e-4 --run-name exp2

# مرحله ۳: ارزیابی مدل پایه و مدل fine-tuned روی test
python scripts/eval.py --run-name baseline --max-samples 1000
python scripts/eval.py --adapter adapters/exp1/final --run-name exp1

# مرحله ۴: استنتاج روی داده جدید
python scripts/infer.py --audio my_recording.wav --adapter adapters/exp1/final

# اختیاری: ادغام adapter با مدل پایه (برای انتشار روی Hugging Face)
python scripts/merge_adapter.py --adapter adapters/exp1/final
```

نوت‌بوک‌های قدم‌به‌قدم در `notebooks/` (سازگار با Google Colab) قرار دارند.

### اجرای سریع روی Google Colab

ساده‌ترین راه اجرا، نوت‌بوک **`run_on_colab.ipynb`** است که همهٔ مراحل (نصب، کلون، آماده‌سازی داده، آموزش، ارزیابی و push نتایج به گیت) را خودکار انجام می‌دهد:

1. [Google Colab](https://colab.research.google.com) را باز کنید → `Runtime` → `Change runtime type` → **T4 GPU**
2. نوت‌بوک `run_on_colab.ipynb` را از همین ریپو باز کنید یا آپلود کنید
3. در سلول تنظیمات، فقط `GITHUB_USER` را با نام کاربری گیت‌هاب خودتان عوض کنید و همهٔ سلول‌ها را به‌ترتیب اجرا کنید

**توجه:** برای push شدن نتایج به ریپوی خودتان، به یک [Personal Access Token](https://github.com/settings/tokens) با مجوز `repo` نیاز دارید (توکن فقط در همان سلول به‌صورت مخفی گرفته می‌شود و در کد ذخیره نمی‌شود).

### ساخت ریپوی خودتان از این کد

```bash
# در گوشی/کامپیوتر خودتان:
git clone https://github.com/<SOURCE-REPO>/PEFT-Persian-ASR.git
cd PEFT-Persian-ASR
git remote set-url origin https://github.com/<YOUR-USERNAME>/PEFT-Persian-ASR.git
git push -u origin main
# سپس از Colab کلون کنید:
#   https://github.com/<YOUR-USERNAME>/PEFT-Persian-ASR.git
```

## ۴. نتایج ارزیابی (Results & Metrics)

> جدول زیر پس از اجرای آموزش و ارزیابی روی split رسمی test تکمیل می‌شود و باید در همین‌جا به‌روزرسانی شود.

| مدل | WER (%) | CER (%) | پارامترهای آموزش‌پذیر |
|---|---|---|---|
| Whisper-small (مدل پایه، بدون fine-tune) | — | — | 0% |
| Whisper-small + LoRA (exp1: r=8, α=16, lr=1e-4) | — | — | ~0.3% |
| Whisper-small + LoRA (exp2: r=32, α=64, lr=3e-4) | — | — | ~1.2% |

![نمودار مقایسه WER](assets/wer_comparison.png)

- نتایج کامل و تحلیل خطا: `assets/eval_*.json`
- مقایسه هر کلیپ به‌صورت تفصیلی: `assets/eval_*_per_clip.csv`

## ۵. تحلیل خطا (Error Analysis)

اسکریپت `scripts/eval.py` بعد از ارزیابی، WER را در این ابعاد تجزیه می‌کند تا مشخص شود مدل **در کدام نوع داده ضعیف عمل می‌کند**:

| بُعد تحلیل | شرح |
|---|---|
| لحن (هیوریستیک) | مقایسه WER در نمونه‌های رسمی در برابر محاوره‌ای (با تشخیص نشانگرهای محاوره مانند «می‌»، «ایه»، «داره») |
| طول کلیپ | مقایسه کلیپ‌های ≤5 ثانیه با کلیپ‌های بلندتر |
| گوینده | شناسایی گوینده‌هایی که مدل روی صدای آن‌ها ضعیف‌تر است |
| بدترین کلیپ‌ها | ۲۰ نمونه با بیشترین WER برای بررسی دستی (`eval_*.json`) |

**ضعف‌های احتمالی مدل (پیش از اجرا، بر اساس ادبیات موضوع):**
- نمونه‌های محاوره‌ای با حذف آواها و کشیدگی صدا (نکره، اِمم)
- اصطلاحات تخصصی و نام‌های خاص (اسامی ایرانی کم‌بسامد)
- کلیپ‌های خیلی کوتاه بدون کانتکست
- گفتار طبیعی/مکالمه‌ای خارج از سبک read-speech دیتاست (مثلاً صدای تلفن فشرده در مراکز تماس واقعی)

## ۶. نمونه‌های خروجی (Inference Samples)

۱۰ نمونه مقایسه کیفی مرجع/پیش‌بینی پس از هر اجرای ارزیابی به‌صورت خودکار در
`assets/samples_*.md` ذخیره می‌شود. خلاصه ۳ نمونه پس از آموزش این‌جا درج می‌شود:

| # | متن مرجع | خروجی مدل پایه | خروجی مدل بهبودیافته |
|---|---|---|---|
| ۱ | — | — | — |
| ۲ | — | — | — |
| ۳ | — | — | — |

## ۷. محدودیت‌ها و توسعه‌های آتی (Limitations & Future Work)

**محدودیت‌ها:**
- دیتاست Neyshekar عمدتاً **گفتار خوانده‌شده** است؛ تعمیم به صدای تلفن فشرده و مکالمه آزاد مراکز تماس واقعی نیازمند داده بیشتر است
- لیبل رسمی/محاوره در نسخه Hugging Face موجود نیست و تحلیل لحن با هیوریستیک انجام می‌شود
- حجم دیتاست (~92 ساعت train) برای وظایف سخت‌تر مانند ضبط نویزی کافی نیست

**ایده‌های توسعه:**
- افزودن [Common Voice فارسی](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0) یا FLEURS-fa به داده آموزش برای افزایش تنوع گوینده
- QLoRA (کوانتیزاسیون 4bit) برای آموزش Whisper-medium روی GPU کوچک‌تر
- DPO /pseudo-labeling روی داده بدون رونوشت (self-training) برای داده دامنه واقعی کال‌سنتر
- انتشار Model Card روی Hugging Face و دموی Gradio

## ساختار مخزن

```
PEFT-Persian-ASR/
├── README.md               # همین گزارش
├── requirements.txt        # کتابخانه‌های موردنیاز
├── configs/config.yaml     # پیکربندی داده و هایپرپارامترها (+ دو تنظیم مقایسه)
├── notebooks/              # نوت‌بوک‌های آماده‌سازی، آموزش، ارزیابی و دمو
├── scripts/                # prepare_data.py ، train.py ، eval.py ، infer.py ، merge_adapter.py
├── adapters/               # وزن‌های adapter هر اجرا (پس از آموزش)
└── assets/                 # آمار، نمودارها، جداول مقایسه و نمونه خروجی
```

## استناد

اگر از دیتاست Neyshekar استفاده می‌کنید:

```bibtex
@article{amirivojdan2026neyshekar,
  title={Neyshekar: An Open Persian Read-Speech Corpus for Automatic Speech Recognition},
  author={Amirivojdan, Ahmad and Nadiri, Farzad and Alizadeh, Abolfazl and Yaraghi, Shaghayegh},
  journal={arXiv preprint arXiv:2609.14542},
  year={2026},
  doi={10.48550/arXiv.2609.14542}
}
```

## لایسنس

کد این مخزن: MIT — دیتاست: CC0 1.0 (بدون نیاز به اجازه، با مسئولیت رعایت حریم خصوصی گوینده‌ها؛ از تلاش برای شناسایی گوینده‌ها خودداری کنید).
