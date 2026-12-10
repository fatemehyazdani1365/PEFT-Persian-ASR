#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
مرحله ۴ - استنتاج (فاز چهارم پروژه)
-----------------------------------
تبدیل گفتار به متن برای فایل‌های صوتی جدید (wav / mp3 / flac / m4a).

نحوه اجرا:
    # با مدل fine-tuned:
    python scripts/infer.py --audio samples/voice1.wav \
        --adapter adapters/exp1_r8_alpha16_lr1e-4/final

    # با مدل پایه (برای مقایسه):
    python scripts/infer.py --audio samples/voice1.wav
"""

import argparse
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_audio(path: Path, target_sr: int = 16000):
    import librosa

    audio, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return audio, sr


def main() -> None:
    parser = argparse.ArgumentParser(description="تبدیل گفتار به متن با Whisper فارسی")
    parser.add_argument("--audio", required=True, nargs="+", help="مسیر فایل(های) صوتی")
    parser.add_argument("--adapter", default=None, help="مسیر adapter (اختیاری)")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--chunk-seconds", type=int, default=30, help="طول پنجره برای فایل‌های بلند")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(
        cfg["base_model"], language=cfg["language"], task=cfg["task"]
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(cfg["base_model"], torch_dtype=dtype)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"adapter بارگذاری شد: {args.adapter}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    for audio_path in args.audio:
        path = Path(audio_path)
        if not path.exists():
            print(f"[!] فایل پیدا نشد: {path}")
            continue
        audio, sr = load_audio(path, target_sr=cfg["dataset"]["sampling_rate"])
        total = len(audio) / sr
        seg_len = args.chunk_seconds * sr
        pieces = [audio[i: i + seg_len] for i in range(0, len(audio), seg_len)] or [audio]

        forced = processor.get_decoder_prompt_ids(language=cfg["language"], task=cfg["task"])
        transcripts = []
        for seg in pieces:
            inputs = processor(audio=seg, sampling_rate=sr, return_tensors="pt")
            inputs = {k: v.to(device, dtype=dtype if v.dtype.is_floating_point else v.dtype)
                      for k, v in inputs.items()}
            with torch.no_grad():
                ids = model.generate(inputs["input_features"],
                                     forced_decoder_ids=forced,
                                     max_length=cfg["training"]["max_gen_length"])
            transcripts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())

        text = " ".join(t for t in transcripts if t)
        print(f"\n[{path.name}] ({total:.1f} ثانیه)")
        print(text)

    print("\nتمام شد.")


if __name__ == "__main__":
    main()
