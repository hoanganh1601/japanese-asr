"""Compare base/LoRA greedy and beam-3 on held-out short validation clips."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoProcessor, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from asr_data_utils import compute_metrics, load_samples_from_dir, load_audio_16k_mono, split_train_val
from benchmark_asr import _transcribe_jap_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=200)
    args = parser.parse_args()
    if not (args.adapter / "adapter_model.safetensors").is_file():
        parser.error("Missing adapter weights")
    if args.sample_size < 1:
        parser.error("sample-size must be positive")
    samples, _ = load_samples_from_dir(ROOT / "JAP/train_audio", min_duration=0.5, max_duration=30)
    if len(samples) != 52920:
        parser.error("Original 52,920-row manifest required")
    _, val = split_train_val(samples, val_ratio=0.03, seed=42)
    eligible = [s for s in val if 5 <= s.duration <= 12]
    random.Random(20261203).shuffle(eligible)
    selected = eligible[:args.sample_size]
    if len(selected) != args.sample_size:
        parser.error("Not enough short validation samples")
    args.output.mkdir(parents=True, exist_ok=False)
    selection = {"seed": 42, "selection_seed": 20261203, "duration_range_sec": [5, 12],
                 "selection": [{"id": s.id, "source": s.category, "duration": s.duration} for s in selected]}
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    model_dir = ROOT / "JAP/models/kotoba-whisper-v2.0"
    proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    base = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True)
    base.generation_config.max_length = None
    model = PeftModel.from_pretrained(base, str(args.adapter)).to("cuda").eval()
    result = {"adapter": str(args.adapter.resolve()), "sample_count": len(selected),
              "source_counts": dict(Counter(s.category for s in selected)), "runs": {}}
    for tag, use_adapter, beams in [("base_beam1", False, 1), ("lora_beam1", True, 1),
                                    ("lora_beam3", True, 3), ("base_beam3", False, 3)]:
        model.generation_config.num_beams = beams
        predictions = []
        start = perf_counter()
        with (nullcontext() if use_adapter else model.disable_adapter()):
            with (args.output / f"{tag}.jsonl").open("w", encoding="utf-8") as fh:
                for index, sample in enumerate(selected, 1):
                    audio = load_audio_16k_mono(sample.audio_path)
                    pred = _transcribe_jap_audio(model, proc, audio)
                    rec = {"id": sample.id, "source": sample.category, "ref": sample.text, "pred": pred}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    predictions.append(rec)
                    if index == 1 or index % 25 == 0 or index == len(selected):
                        print(f"{tag}: {index}/{len(selected)}", flush=True)
        elapsed = perf_counter() - start
        refs = [r["ref"] for r in predictions]
        preds = [r["pred"] for r in predictions]
        metrics = {k: round(v * 100, 3) for k, v in compute_metrics(refs, preds, "JAP").items()}
        by_source = {}
        for source in sorted(result["source_counts"]):
            rows = [r for r in predictions if r["source"] == source]
            by_source[source] = {k: round(v * 100, 3) for k, v in compute_metrics(
                [r["ref"] for r in rows], [r["pred"] for r in rows], "JAP").items()}
        result["runs"][tag] = {"metrics_pct": metrics, "by_source": by_source,
                                "elapsed_sec": round(elapsed, 2)}
        (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{tag}: {metrics}", flush=True)
    print(f"Saved: {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
