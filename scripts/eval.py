#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
مرحله ۳ - ارزیابی و تحلیل خطا (فاز سوم پروژه)
---------------------------------------------
مدل پایه و مدل fine-tuned (با LoRA) را روی split رسمی test مقایسه می‌کند:
  * WER / CER کلی
  * تحلیل خطا بر اساس: طول کلیپ، گوینده، محاوره‌ای بودن متن (هیوریستیک)
  * جدول مقایسه ۱۰ نمونه کیفی (مرجع / مدل پایه / مدل بهبودیافته)

نحوه اجرا:
    python scripts/eval.py --adapter adapters/exp1_r8_alpha16_lr1e-4/final
    python scripts/eval.py --adapter adapters/exp2_r32_alpha64_lr3e-4/final \
        --run-name exp2 --max-samples 500
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# نشانگرهای محاوره‌ای رایج فارسی (هیوریستیک تحلیل خطا، نه لیبل رسمی)
COLLOQUIAL_MARKERS = ("می‌", "ها", "ست", "ایه", "رو", "تو", "بریم", "بگو", "داره", "بدم", "نمیشه", "چیه")


def is_informal(text: str) -> bool:
    """هیوریستیک ساده برای تخمین لحن محاوره‌ای (دیتاست HF فیلد register ندارد)."""
    return any(m in text for m in COLLOQUIAL_MARKERS)


def load_model(base_model: str, adapter: str | None, fp16: bool):
    from transformers import WhisperForConditionalGeneration

    dtype = torch.float16 if fp16 else torch.float32
    if adapter:
        from peft import PeftModel

        model = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=dtype)
        model = PeftModel.from_pretrained(model, adapter)
        print(f"مدل با adapter بارگذاری شد: {adapter}")
    else:
        model = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=dtype)
        print("مدل پایه (بدون adapter) بارگذاری شد")
    return model.cuda() if torch.cuda.is_available() else model


def transcribe_batch(model, processor, batch_audios, language: str, task: str, max_len: int):
    device = next(model.parameters()).device
    feats = processor(
        audio=[a["array"] for a in batch_audios],
        sampling_rate=batch_audios[0]["sampling_rate"],
        return_tensors="pt",
    ).input_features.to(device, dtype=next(model.parameters()).dtype)
    forced = processor.get_decoder_prompt_ids(language=language, task=task)
    with torch.no_grad():
        ids = model.generate(feats, forced_decoder_ids=forced, max_length=max_len)
    return processor.batch_decode(ids, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="ارزیابی WER/CER و تحلیل خطا")
    parser.add_argument("--adapter", default=None, help="مسیر adapter؛ اگر ندهید مدل پایه ارزیابی می‌شود")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=None, help="برای اجرای سریع‌تر (مثلاً 500)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    import evaluate
    from datasets import load_from_disk
    from transformers import WhisperProcessor

    processor = WhisperProcessor.from_pretrained(
        cfg["base_model"], language=cfg["language"], task=cfg["task"]
    )
    data_dir = PROJECT_ROOT / cfg["dataset"]["local_dir"]
    print(f"بارگذاری split «{args.split}» از {data_dir} ...")
    dataset = load_from_disk(str(data_dir))[args.split]
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    print(f"تعداد نمونه: {len(dataset):,}")

    model = load_model(cfg["base_model"], args.adapter, cfg["training"]["fp16"])

    refs, hyps, durations, speakers, batch = [], [], [], [], []
    bs = cfg["training"]["per_device_eval_batch_size"]
    for i, ex in enumerate(dataset):
        batch.append(ex)
        if len(batch) == bs or i == len(dataset) - 1:
            hyps += transcribe_batch(
                model, processor, [b["audio"] for b in batch],
                cfg["language"], cfg["task"], cfg["training"]["max_gen_length"],
            )
            refs += [b["text"] for b in batch]
            durations += [b.get("duration", 0.0) for b in batch]
            speakers += [b.get("speaker_id", -1) for b in batch]
            batch = []
            done = i + 1
            if done % 200 < bs:
                print(f"  پیشرفت: {done:,}/{len(dataset):,}")

    # ---------- متریک‌های کلی ----------
    wer = evaluate.load("wer").compute(references=refs, predictions=hyps)
    cer = evaluate.load("cer").compute(references=refs, predictions=hyps)
    print(f"\nWER = {wer:.4f} | CER = {cer:.4f}")

    # ---------- تحلیل خطا ----------
    rows = []
    for j, (r, h, d, s) in enumerate(zip(refs, hyps, durations, speakers)):
        import jiwer

        e = jiwer.wer(r, h)
        rows.append({
            "index": j, "reference": r, "hypothesis": h,
            "wer": e, "duration_s": round(d, 2), "speaker_id": s,
            "informal_heuristic": is_informal(r),
            "ref_tokens": len(r.split()),
        })

    def bucketwer(pred):
        sel = [x for x in rows if pred(x)]
        if not sel:
            return None, 0
        return statistics.mean(x["wer"] for x in sel), len(sel)

    formal_wer, n_formal = bucketwer(lambda x: not x["informal_heuristic"])
    informal_wer, n_informal = bucketwer(lambda x: x["informal_heuristic"])
    short_wer, n_short = bucketwer(lambda x: x["duration_s"] <= 5)
    long_wer, n_long = bucketwer(lambda x: x["duration_s"] > 5)

    analysis = {
        "overall": {"wer": round(wer, 4), "cer": round(cer, 4), "clips": len(rows)},
        "by_register_heuristic": {
            "formal": {"mean_wer": round(formal_wer, 4) if formal_wer is not None else None, "clips": n_formal},
            "informal": {"mean_wer": round(informal_wer, 4) if informal_wer is not None else None, "clips": n_informal},
        },
        "by_duration": {
            "short<=5s": {"mean_wer": round(short_wer, 4) if short_wer is not None else None, "clips": n_short},
            "long>5s": {"mean_wer": round(long_wer, 4) if long_wer is not None else None, "clips": n_long},
        },
        "worst_clips": sorted(rows, key=lambda x: -x["wer"])[:20],
    }

    # ---------- ذخیره خروجی‌ها ----------
    out_dir = PROJECT_ROOT / "assets"
    out_dir.mkdir(exist_ok=True)
    tag = args.run_name

    with open(out_dir / f"eval_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump(analysis, fh, ensure_ascii=False, indent=2)

    import csv

    with open(out_dir / f"eval_{tag}_per_clip.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ۱۰ نمونه کیفی (الزام بخش ۶ README)
    import random

    random.seed(cfg["training"]["seed"])
    sample_idx = random.sample(range(len(rows)), min(10, len(rows)))
    with open(out_dir / f"samples_{tag}.md", "w", encoding="utf-8") as fh:
        fh.write("# مقایسه کیفی ۱۰ نمونه (مرجع / پیش‌بینی)\n\n")
        for k, idx in enumerate(sample_idx, 1):
            x = rows[idx]
            fh.write(f"## نمونه {k} (WER={x['wer']:.2f}، طول={x['duration_s']}s)\n")
            fh.write(f"- مرجع: «{x['reference']}»\n")
            fh.write(f"- پیش‌بینی: «{x['hypothesis']}»\n\n")

    print(f"\nنتایج ذخیره شد: assets/eval_{tag}.json و assets/eval_{tag}_per_clip.csv")
    print(f"۱۰ نمونه کیفی: assets/samples_{tag}.md")
    print("برای جدول مقایسه، همین اسکریپت را یک‌بار بدون --adapter (مدل پایه) و یک‌بار با آن اجرا کنید.")


if __name__ == "__main__":
    main()
