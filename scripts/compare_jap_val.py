"""Compare Kotoba base and a LoRA adapter on the training run's validation split.

Both models use the same transcription path as benchmark_asr.py. No test audio
is read, and no model weights or training files are changed.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from asr_data_utils import compute_metrics, load_audio_16k_mono, load_samples_from_dir, split_train_val
from benchmark_asr import _transcribe_jap_audio


def score(rows: list[dict], prediction_key: str) -> dict:
    refs = [row["ref"] for row in rows]
    preds = [row[prediction_key] for row in rows]
    return {key: round(value * 100, 2) for key, value in compute_metrics(refs, preds, "JAP").items()}


def transcribe_pass(samples, processor, model_dir: Path, lora_path: Path | None, output: Path):
    base = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    )
    base.generation_config.max_length = None
    model = (
        PeftModel.from_pretrained(base, str(lora_path)).to("cuda").eval()
        if lora_path is not None
        else base.to("cuda").eval()
    )
    predictions = {}
    with output.open("w", encoding="utf-8") as fh:
        for index, sample in enumerate(samples, 1):
            audio = load_audio_16k_mono(sample.audio_path)
            pred = _transcribe_jap_audio(model, processor, audio)
            row = {"id": sample.id, "category": sample.category,
                   "duration_sec": sample.duration, "ref": sample.text, "pred": pred}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            predictions[sample.id] = pred
            if index == 1 or index % 20 == 0 or index == len(samples):
                print(f"{output.stem}: {index}/{len(samples)}", flush=True)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "JAP/models/kotoba-whisper-v2.0")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "JAP/train_audio")
    parser.add_argument("--lora-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=200)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if not (args.lora_path / "adapter_model.safetensors").is_file():
        parser.error(f"LoRA weights not found: {args.lora_path}")
    if not (args.model_dir / "model.safetensors").is_file():
        parser.error(f"Base weights not found: {args.model_dir}")
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")

    samples, stats = load_samples_from_dir(
        args.data_dir, min_duration=0.5, max_duration=30.0
    )
    if stats["kept"] != 52920:
        parser.error(f"Expected 52,920 eligible rows from the original run; got {stats['kept']}")
    _, validation = split_train_val(samples, val_ratio=0.03, seed=42)
    selected = validation[:args.sample_size]
    if len(selected) != args.sample_size:
        parser.error(f"Only {len(selected)} validation rows are available")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "selection.json").write_text(
        json.dumps({"seed": 42, "validation_rows": len(validation),
                    "selected_ids": [sample.id for sample in selected]},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )
    processor = AutoProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    base_preds = transcribe_pass(
        selected, processor, args.model_dir, None, args.output_dir / "base_predictions.jsonl"
    )
    lora_preds = transcribe_pass(
        selected, processor, args.model_dir, args.lora_path, args.output_dir / "lora_predictions.jsonl"
    )

    paired = [
        {"id": sample.id, "category": sample.category, "duration_sec": sample.duration,
         "ref": sample.text, "base_pred": base_preds[sample.id],
         "lora_pred": lora_preds[sample.id]}
        for sample in selected
    ]
    with (args.output_dir / "paired_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in paired:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_category = defaultdict(list)
    for row in paired:
        by_category[row["category"]].append(row)
    summary = {
        "sample_count": len(paired),
        "base_model": str(args.model_dir.resolve()),
        "lora_adapter": str(args.lora_path.resolve()),
        "inference": "benchmark_asr._transcribe_jap_audio (VAD chunks, attention mask)",
        "overall": {"base": score(paired, "base_pred"), "lora": score(paired, "lora_pred")},
        "by_category": {
            category: {"count": len(rows), "base": score(rows, "base_pred"),
                       "lora": score(rows, "lora_pred")}
            for category, rows in sorted(by_category.items())
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {args.output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
