#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ادغام وزن‌های LoRA با مدل پایه (merge)
--------------------------------------
خروجی یک مدل کامل Whisper است که دیگر نیازی به کتابخانه peft ندارد
(مناسب برای انتشار روی Hugging Face).

نحوه اجرا:
    python scripts/merge_adapter.py --adapter adapters/exp1_r8_alpha16_lr1e-4/final
"""

import argparse
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge کردن adapter با مدل پایه")
    parser.add_argument("--adapter", required=True, help="مسیر پوشه adapter")
    parser.add_argument("--output", default=None, help="مسیر خروجی (پیش‌فرض: <adapter>-merged)")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    adapter_path = Path(args.adapter)
    out_path = Path(args.output) if args.output else adapter_path.with_name(adapter_path.name + "-merged")

    print(f"بارگذاری مدل پایه: {cfg['base_model']}")
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg["base_model"], torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    print(f"بارگذاری adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)

    print("ادغام وزن‌ها (merge_and_unload) ...")
    model = model.merge_and_unload()

    print(f"ذخیره مدل کامل در: {out_path}")
    model.save_pretrained(str(out_path))

    processor = WhisperProcessor.from_pretrained(
        cfg["base_model"], language=cfg["language"], task=cfg["task"]
    )
    processor.save_pretrained(str(out_path))

    size_mb = sum(f.stat().st_size for f in out_path.rglob("*") if f.is_file()) / 1e6
    print(f"تمام شد - حجم مدل: {size_mb:.0f} MB")


if __name__ == "__main__":
    main()
