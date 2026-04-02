#!/usr/bin/env python3
"""Merge LoRA adapter, convert to GGUF, create/push Ollama model.

Prerequisites:
- `ollama` installed and running
- `llama.cpp` built locally (for convert + quantize)

Example:
  python publish_to_ollama.py \
    --base-model Qwen/Qwen2.5-3B-Instruct \
    --adapter-dir out/words-lora/adapter \
    --work-dir out/ollama_build \
    --llama-cpp-dir ~/src/llama.cpp \
    --ollama-model yourname/khmer-words:q4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(cmd: list[str]) -> None:
    print("+", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def load_meta(meta_path: Path | None) -> dict:
    if not meta_path:
        return {}
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def merge_adapter(base_model: str, adapter_dir: Path, merged_dir: Path) -> None:
    print("Merging LoRA adapter into base model...")

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

    peft_model = PeftModel.from_pretrained(base, adapter_dir)
    merged = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)


def convert_to_gguf(llama_cpp_dir: Path, merged_dir: Path, gguf_f16: Path) -> None:
    convert_py = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_py.exists():
        raise FileNotFoundError(f"Missing converter: {convert_py}")

    run(
        [
            "python3",
            str(convert_py),
            str(merged_dir),
            "--outfile",
            str(gguf_f16),
            "--outtype",
            "f16",
        ]
    )


def quantize_gguf(llama_cpp_dir: Path, gguf_f16: Path, gguf_quant: Path, quant: str) -> None:
    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not quantize_bin.exists():
        raise FileNotFoundError(
            f"Missing quantizer binary: {quantize_bin} (build llama.cpp first)"
        )

    run([str(quantize_bin), str(gguf_f16), str(gguf_quant), quant])


def make_modelfile(modelfile: Path, gguf_path: Path, system_prompt: str) -> None:
    modelfile.write_text(
        (
            f"FROM {gguf_path.resolve()}\n"
            f'SYSTEM """{system_prompt}"""\n'
            "TEMPLATE \"\"\"{{ .Prompt }}\"\"\"\n"
            "PARAMETER temperature 0.2\n"
            "PARAMETER top_p 0.9\n"
        ),
        encoding="utf-8",
    )


def ensure_cmd(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required command not found: {name}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Publish LoRA-trained model to Ollama")

    p.add_argument("--meta", type=Path, default=Path("out/words-lora/training_meta.json"))
    p.add_argument("--base-model", type=str, default=None)
    p.add_argument("--adapter-dir", type=Path, default=Path("out/words-lora/adapter"))

    p.add_argument("--work-dir", type=Path, default=Path("out/ollama_build"))
    p.add_argument("--llama-cpp-dir", type=Path, required=True)

    p.add_argument("--quant", type=str, default="Q4_K_M")
    p.add_argument("--skip-quant", action="store_true")

    p.add_argument("--ollama-model", type=str, required=True)
    p.add_argument(
        "--system-prompt",
        type=str,
        default="You are a Khmer dictionary assistant. Give concise Khmer definitions and examples.",
    )
    p.add_argument("--test-prompt", type=str, default="ពាក្យ៖ កក")
    p.add_argument("--skip-push", action="store_true")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    ensure_cmd("ollama")

    meta = load_meta(args.meta if args.meta.exists() else None)
    base_model = args.base_model or meta.get("base_model")
    if not base_model:
        raise ValueError("Provide --base-model or ensure it exists in --meta JSON")

    adapter_dir = args.adapter_dir
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter dir not found: {adapter_dir}")

    work_dir = args.work_dir
    merged_dir = work_dir / "merged_model"
    gguf_f16 = work_dir / "model-f16.gguf"
    gguf_out = work_dir / (f"model-{args.quant}.gguf" if not args.skip_quant else "model-f16.gguf")
    modelfile = work_dir / "Modelfile"

    work_dir.mkdir(parents=True, exist_ok=True)

    merge_adapter(base_model=base_model, adapter_dir=adapter_dir, merged_dir=merged_dir)
    convert_to_gguf(args.llama_cpp_dir, merged_dir, gguf_f16)

    if args.skip_quant:
        final_gguf = gguf_f16
    else:
        quantize_gguf(args.llama_cpp_dir, gguf_f16, gguf_out, args.quant)
        final_gguf = gguf_out

    make_modelfile(modelfile, final_gguf, args.system_prompt)

    run(["ollama", "create", args.ollama_model, "-f", str(modelfile)])
    run(["ollama", "run", args.ollama_model, args.test_prompt])

    if not args.skip_push:
        run(["ollama", "push", args.ollama_model])

    print("Done.")
    print(f"Model: {args.ollama_model}")
    print(f"GGUF: {final_gguf}")


if __name__ == "__main__":
    main()
