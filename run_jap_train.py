"""Standalone CLI launcher for Japanese LoRA fine-tuning & benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
for p in (ROOT_DIR / "scripts", ROOT_DIR / "JAP"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmark_asr import run_benchmark
from train_jap import JapTrainConfig, train_jap


def main() -> None:
    cfg_json = ROOT_DIR / "JAP" / "model_config.json"
    model_cfg = json.loads(cfg_json.read_text(encoding="utf-8")) if cfg_json.exists() else {}
    default_model_dir = ROOT_DIR / "JAP" / model_cfg.get("local_model_dir", "models/kotoba-whisper-v2.0")

    p = argparse.ArgumentParser(description="Standalone JAP ASR LoRA Training & Benchmark CLI")
    p.add_argument("--model-dir", type=Path, default=default_model_dir)
    p.add_argument("--data-dir", type=Path, default=ROOT_DIR / "JAP" / "train_audio")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--val-manifest", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=ROOT_DIR / "JAP" / "checkpoints")
    p.add_argument("--resume-lora", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-duration", type=float, default=30.0)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--max-eval-samples", type=int, default=40)
    p.add_argument("--merge-lora", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--eval-before-train", action="store_true")
    p.add_argument("--eval-after-train", action="store_true")
    p.add_argument("--bench-categories", type=str, default="short,medium,long,super_long")
    p.add_argument("--bench-max-per-cat", type=int, default=0)
    args = p.parse_args()

    cats = [c.strip() for c in args.bench_categories.split(",") if c.strip()]
    if args.eval_before_train and not args.dry_run:
        run_benchmark(lang="JAP", lora_path=None, tag="before_base", categories=cats, max_per_category=args.bench_max_per_cat)

    cfg = JapTrainConfig(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        manifest_path=args.manifest,
        val_manifest_path=args.val_manifest,
        output_dir=args.output_dir,
        resume_lora=args.resume_lora,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_duration=args.max_duration,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        max_eval_samples=args.max_eval_samples,
        merge_lora=args.merge_lora,
        dry_run=args.dry_run,
    )
    run_dir = train_jap(cfg)

    if args.eval_after_train and run_dir is not None and not args.dry_run:
        best_lora = run_dir / "best_lora"
        lora_to_eval = best_lora if best_lora.exists() else (run_dir / "final_lora")
        run_benchmark(lang="JAP", lora_path=lora_to_eval, tag="after_lora", categories=cats, max_per_category=args.bench_max_per_cat)


if __name__ == "__main__":
    main()
