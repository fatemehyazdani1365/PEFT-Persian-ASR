#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
مرحله ۲ - آموزش (فاز دوم پروژه): Fine-tune Whisper فارسی با LoRA
----------------------------------------------------------------
مدل پایه Whisper را با تکنیک LoRA (از کتابخانه peft) روی دادهٔ
پردازش‌شدهٔ Neyshekar آموزش می‌دهد و adapter را ذخیره می‌کند.

نحوه اجرا:
    python scripts/train.py --config configs/config.yaml
    # اجرای تنظیم دوم برای مقایسه (رتبه بالاتر):
    python scripts/train.py --config configs/config.yaml \
        --lora-r 32 --lora-alpha 64 --lr 3e-4 --run-name exp2_r32_alpha64_lr3e-4
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import torch
import yaml
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--run-name", default=None, help="نام اجرا؛ پیش‌فرض از کانفیگ خوانده می‌شود")
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--resume-from", default=None, help="مسیر checkpoint برای ادامه آموزش")


def apply_overrides(cfg: dict, args) -> dict:
    cfg["peft"]["r"] = args.lora_r or cfg["peft"]["r"]
    cfg["peft"]["lora_alpha"] = args.lora_alpha or cfg["peft"]["lora_alpha"]
    cfg["training"]["learning_rate"] = args.lr or cfg["training"]["learning_rate"]
    cfg["training"]["num_train_epochs"] = args.epochs or cfg["training"]["num_train_epochs"]
    cfg["training"]["per_device_train_batch_size"] = (
        args.batch_size or cfg["training"]["per_device_train_batch_size"]
    )
    cfg["training"]["gradient_accumulation_steps"] = (
        args.grad_accum or cfg["training"]["gradient_accumulation_steps"]
    )
    cfg["training"]["run_name"] = args.run_name or cfg["training"]["run_name"]
    return cfg


# ---------------------------------------------------------------
# کولاتور داده (استاندارد ویسپر)
# ---------------------------------------------------------------
@dataclass
class SpeechSeq2SeqCollator:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ---------------------------------------------------------------
# محاسبه WER حین ارزیابی
# ---------------------------------------------------------------
def make_compute_metrics(processor):
    import evaluate

    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        pred_ids[pred_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper فارسی با LoRA")
    parse_overrides(parser)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = apply_overrides(yaml.safe_load(fh), args)

    tr_cfg, peft_cfg = cfg["training"], cfg["peft"]
    run_name = tr_cfg["run_name"]
    adapter_dir = PROJECT_ROOT / tr_cfg["output_dir"] / run_name
    adapter_dir.mkdir(parents=True, exist_ok=True)

    # ---------- داده ----------
    print(f"== بارگذاری داده پردازش‌شده از {cfg['dataset']['local_dir']} ==")
    from datasets import load_from_disk

    dataset = load_from_disk(str(PROJECT_ROOT / cfg["dataset"]["local_dir"]))
    train_ds = dataset["train"]
    eval_ds = dataset["validation"]
    print(f"   train: {len(train_ds):,} | validation: {len(eval_ds):,}")

    # ---------- پردازشگر و ویژگی‌ها ----------
    processor = WhisperProcessor.from_pretrained(
        cfg["base_model"], language=cfg["language"], task=cfg["task"]
    )

    def prepare(example):
        audio = example["audio"]
        feats = processor(
            audio=audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt"
        )
        example["input_features"] = feats.input_features[0]
        example["labels"] = processor.tokenizer(example["text"]).input_ids
        return example

    train_ds = train_ds.map(prepare, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(prepare, remove_columns=eval_ds.column_names)

    # ---------- مدل ----------
    print(f"== بارگذاری {cfg['base_model']} ==")
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg["base_model"],
        torch_dtype=torch.float16 if tr_cfg["fp16"] else torch.float32,
        low_cpu_mem_usage=True,
    )
    model.generation_config.language = cfg["language"]
    model.generation_config.task = cfg["task"]
    model.generation_config.forced_decoder_ids = None

    # ---------- LoRA ----------
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=peft_cfg["r"],
        lora_alpha=peft_cfg["lora_alpha"],
        lora_dropout=peft_cfg["lora_dropout"],
        bias=peft_cfg["bias"],
        target_modules=peft_cfg["target_modules"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if tr_cfg["gradient_checkpointing"]:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    # ---------- آرگومان‌های آموزش ----------
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(adapter_dir),
        run_name=run_name,
        num_train_epochs=tr_cfg["num_train_epochs"],
        per_device_train_batch_size=tr_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tr_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tr_cfg["gradient_accumulation_steps"],
        learning_rate=tr_cfg["learning_rate"],
        warmup_ratio=tr_cfg["warmup_ratio"],
        lr_scheduler_type=tr_cfg["lr_scheduler_type"],
        fp16=tr_cfg["fp16"],
        gradient_checkpointing=tr_cfg["gradient_checkpointing"],
        logging_steps=tr_cfg["logging_steps"],
        eval_strategy=tr_cfg["eval_strategy"],
        eval_steps=tr_cfg["eval_steps"],
        save_steps=tr_cfg["save_steps"],
        save_total_limit=tr_cfg["save_total_limit"],
        load_best_model_at_end=tr_cfg["load_best_model_at_end"],
        metric_for_best_model=tr_cfg["metric_for_best_model"],
        greater_is_better=tr_cfg["greater_is_better"],
        predict_with_generate=tr_cfg["predict_with_generate"],
        generation_max_length=tr_cfg["max_gen_length"],
        report_to=tr_cfg["report_to"],
        seed=tr_cfg["seed"],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=SpeechSeq2SeqCollator(processor),
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor,
    )

    # ---------- آموزش ----------
    print(f"== شروع آموزش: {run_name} ==")
    trainer.train(resume_from_checkpoint=args.resume_from)

    # ---------- ذخیره adapter ----------
    final_dir = adapter_dir / "final"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    metrics = trainer.evaluate()
    with open(adapter_dir / "val_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    print("\n===== خلاصه آموزش =====")
    print(f"adapter ذخیره شد در: {final_dir}")
    print(f"WER روی validation: {metrics.get('eval_wer', float('nan')):.4f}")
    print("قدم بعدی: python scripts/eval.py --adapter " + str(final_dir))


if __name__ == "__main__":
    main()
