#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
مرحله ۱ - آماده‌سازی داده (فاز اول پروژه)
------------------------------------------
دیتاست Neyshekar v6 را از Hugging Face بارگذاری می‌کند، متن‌ها را
نرمال‌سازی می‌کند، کلیپ‌های نامعتبر را فیلتر می‌کند و آمار نهایی را
به همراه نسخهٔ پردازش‌شده روی دیسک ذخیره می‌کند.

نحوه اجرا:
    python scripts/prepare_data.py --config configs/config.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------
# نرمال‌سازی متن فارسی
# ---------------------------------------------------------------
ARABIC_TO_PERSIAN = {
    "\u064a": "\u06cc",  # ي -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u0629": "\u0647",  # ة -> ه
    "\u0621": "\u0622",  # ء -> آ (حدسی؛ برای هم‌ترازی ارزیابی)
}
DIACRITICS = ["\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650",
              "\u0651", "\u0652", "\u0653", "\u0654", "\u0655", "\u0670"]
PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_persian(text: str) -> str:
    """نرمال‌سازی حداقلی و امن متن فارسی برای WER منصفانه."""
    if not isinstance(text, str):
        return ""
    for src, dst in ARABIC_TO_PERSIAN.items():
        text = text.replace(src, dst)
    for d in DIACRITICS:
        text = text.replace(d, "")
    text = text.translate(PERSIAN_DIGITS)
    text = text.replace("\u200c", " ")  # نیم‌فاصله -> فاصله (برای تایکنایزر Whisper)
    text = " ".join(text.split())       # حذف فاصله‌های اضافی
    return text.strip()


# ---------------------------------------------------------------
# بارگذاری و پردازش
# ---------------------------------------------------------------
def load_and_process(cfg: dict, num_proc: int = 4) -> dict:
    from datasets import Audio, load_dataset

    ds_cfg = cfg["dataset"]
    print(f"[1/5] بارگذاری {ds_cfg['hf_id']} از Hugging Face ...")
    raw = load_dataset(ds_cfg["hf_id"])

    print(f"[2/5] فیلتر کلیپ‌ها: طول {ds_cfg['min_clip_seconds']}-{ds_cfg['max_clip_seconds']} ثانیه ...")
    def keep(example):
        dur = example.get("duration") or 0.0
        return (
            ds_cfg["min_clip_seconds"] <= dur <= ds_cfg["max_clip_seconds"]
            and bool(example.get("text"))
            and len(example["text"].strip()) >= ds_cfg["min_text_chars"]
        )
    filtered = raw.filter(keep, num_proc=num_proc)

    print("[3/5] نرمال‌سازی متن فارسی ...")
    def clean(example):
        example["text"] = normalize_persian(example["text"])
        return example
    filtered = filtered.map(clean, num_proc=num_proc)

    print(f"[4/5] ست‌کردن نرخ نمونه‌برداری روی {ds_cfg['sampling_rate']} Hz ...")
    filtered = filtered.cast_column("audio", Audio(sampling_rate=ds_cfg["sampling_rate"]))

    print("[5/5] ذخیره‌سازی روی دیسک و محاسبه آمار ...")
    out_dir = PROJECT_ROOT / ds_cfg["local_dir"]
    filtered.save_to_disk(str(out_dir))

    stats = {}
    for split in filtered:
        f = filtered[split]
        hours = sum(f["duration"]) / 3600 if "duration" in f.column_names else None
        stats[split] = {
            "clips": len(f),
            "hours": round(hours, 2) if hours else "n/a",
            "speakers": len(set(f["speaker_id"])) if "speaker_id" in f.column_names else "n/a",
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="آماده‌سازی دیتاست Neyshekar برای آموزش Whisper")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--num-proc", type=int, default=4)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    stats = load_and_process(cfg, num_proc=args.num_proc)

    (PROJECT_ROOT / "assets").mkdir(exist_ok=True)
    with open(PROJECT_ROOT / "assets" / "data_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print("\n===== آمار نهایی داده‌ها =====")
    print(f"{'split':<12}{'clips':>10}{'hours':>10}{'speakers':>10}")
    for split, s in stats.items():
        print(f"{split:<12}{s['clips']:>10}{str(s['hours']):>10}{str(s['speakers']):>10}")
    print(f"\nداده پردازش‌شده در: {PROJECT_ROOT / cfg['dataset']['local_dir']}")
    print("آمار در: assets/data_stats.json")
    print("\nقدم بعدی: python scripts/train.py --config configs/config.yaml")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nقطع شد توسط کاربر.")
