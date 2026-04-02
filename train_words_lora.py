#!/usr/bin/env python3
"""Fine-tune a Khmer dictionary assistant from words.csv using LoRA.

Example:
  python train_words_lora.py \
    --csv words.csv \
    --base-model meta-llama/Llama-3.2-3B-Instruct \
    --output-dir out/words-lora
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


SYSTEM_PROMPT = (
    "You are a Khmer dictionary assistant. "
    "Answer in Khmer and provide concise, accurate definitions."
)


def build_prompt(word: str, pos: str, pro: str) -> str:
    details = []
    if pos:
        details.append(f"POS: {pos}")
    if pro:
        details.append(f"Pronunciation: {pro}")

    meta = "\n".join(details)
    if meta:
        meta = "\n" + meta

    return (
        "[INST] <<SYS>>\n"
        f"{SYSTEM_PROMPT}\n"
        "<</SYS>>\n\n"
        f"Word: {word}{meta}\n"
        "Give the definition and one example.\n"
        "[/INST]\n"
    )


def build_response(definition: str, example: str) -> str:
    parts = []
    parts.append(f"និយមន័យ៖ {definition.strip()}")
    if example and str(example).strip():
        parts.append(f"ឧទាហរណ៍៖ {str(example).strip()}")
    return "\n".join(parts)


def load_dataset_from_csv(csv_path: Path) -> Dataset:
    df = pd.read_csv(csv_path)

    required_cols = {"word", "pos", "pro", "definition", "example"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")

    df = df.fillna("")

    texts = []
    for _, row in df.iterrows():
        word = str(row["word"]).strip()
        definition = str(row["definition"]).strip()
        if not word or not definition:
            continue

        prompt = build_prompt(word=word, pos=str(row["pos"]).strip(), pro=str(row["pro"]).strip())
        answer = build_response(definition=definition, example=str(row["example"]))
        texts.append({"text": prompt + answer})

    if not texts:
        raise ValueError("No valid rows found in CSV after filtering empty word/definition")

    return Dataset.from_list(texts)


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int) -> Dataset:
    def _tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = dataset.map(_tok, batched=True, remove_columns=["text"])
    return tokenized


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LoRA model from Khmer words CSV")
    p.add_argument("--csv", type=Path, default=Path("words.csv"), help="Path to words.csv")
    p.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Hugging Face base model name",
    )
    p.add_argument("--output-dir", type=Path, default=Path("out/words-lora"))
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)

    raw_ds = load_dataset_from_csv(args.csv)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized_ds = tokenize_dataset(raw_ds, tokenizer, args.max_length)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=args.warmup_ratio,
        logging_steps=20,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to=[],
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized_ds,
        data_collator=collator,
    )

    trainer.train()

    adapter_dir = args.output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    with (args.output_dir / "training_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model": args.base_model,
                "csv": str(args.csv),
                "num_examples": len(raw_ds),
                "adapter_dir": str(adapter_dir),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Training complete. Adapter saved to: {adapter_dir}")


if __name__ == "__main__":
    main()
