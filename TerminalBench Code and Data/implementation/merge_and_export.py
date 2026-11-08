#!/usr/bin/env python3
"""
Merge LoRA adapters with base model and export for deployment.

Creates a full-weight model that can be uploaded to Azure AI Foundry
or served locally with vLLM/Ollama.

Usage:
    python merge_and_export.py --model teacher  [--output-dir ./output/merged_teacher]
    python merge_and_export.py --model student  [--output-dir ./output/merged_student]
    python merge_and_export.py --lora-dir ./output/teacher --output-dir ./output/merged_teacher
"""

import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA and export model")
    parser.add_argument("--model", choices=["teacher", "student"],
                        help="Which model to merge (uses default paths)")
    parser.add_argument("--lora-dir", default=None,
                        help="Path to LoRA adapter directory (overrides --model)")
    parser.add_argument("--output-dir", default=None,
                        help="Where to save merged model")
    parser.add_argument("--base-model", default=BASE_MODEL_NAME,
                        help="Base model name")
    parser.add_argument("--push-to-hub", default=None,
                        help="HuggingFace Hub repo to push to (e.g., user/model-name)")
    args = parser.parse_args()

    # Resolve paths
    if args.lora_dir:
        lora_dir = args.lora_dir
    elif args.model == "teacher":
        lora_dir = "./output/teacher"
    elif args.model == "student":
        lora_dir = "./output/student"
    else:
        parser.error("Specify --model or --lora-dir")

    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"./output/merged_{args.model or 'model'}"

    print("=" * 70)
    print("MERGE LoRA ADAPTER WITH BASE MODEL")
    print("=" * 70)
    print(f"Base model:  {args.base_model}")
    print(f"LoRA dir:    {lora_dir}")
    print(f"Output dir:  {output_dir}")

    if not os.path.exists(lora_dir):
        print(f"\n[ERROR] LoRA directory not found: {lora_dir}")
        return

    # Load base model in full precision for merging
    print("\n[1/4] Loading base model (full precision)...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    # Load LoRA adapter
    print("[2/4] Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, lora_dir)

    # Merge
    print("[3/4] Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    # Save
    print(f"[4/4] Saving merged model to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Optionally push to Hub
    if args.push_to_hub:
        print(f"\nPushing to HuggingFace Hub: {args.push_to_hub}")
        model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"  [OK] Pushed to {args.push_to_hub}")

    print("\n" + "=" * 70)
    print("MERGE COMPLETE")
    print(f"  Output: {output_dir}")
    print(f"  Model files: {os.listdir(output_dir)[:5]}...")
    print("\nNext steps:")
    print("  1. Upload to Azure AI Foundry as a custom model")
    print("  2. Or serve locally: vllm serve " + output_dir)
    print("  3. Or push to HF Hub: --push-to-hub <repo>")
    print("=" * 70)


if __name__ == "__main__":
    main()
