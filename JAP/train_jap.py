"""
LoRA fine-tuning pipeline (BF16) for JAP: kotoba-tech/kotoba-whisper-v2.0
Optimized for 100h training on NVIDIA RTX A4000 (16GB VRAM) on Windows Native.

Features:
- Tracks BOTH Morph-WER (MeCab + UniDic via fugashi) and CER on validation; saves best_lora by lowest Morph-WER.
- Periodic checkpointing & validation (--save-steps / --eval-steps) + --resume-lora support.
- Safe gradient checkpointing + BF16 + gradient clipping + ETA logging.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoProcessor,
    WhisperForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import (
    TARGET_SR,
    AudioSample,
    compute_metrics,
    load_audio_16k_mono,
    load_samples_from_dir,
    split_train_val,
)
from benchmark_asr import _transcribe_jap_audio


@dataclass
class JapTrainConfig:
    model_dir: Path = ROOT_DIR / "JAP" / "models" / "kotoba-whisper-v2.0"
    data_dir: Path = ROOT_DIR / "JAP" / "train_audio"
    manifest_path: Path | None = None
    val_manifest_path: Path | None = None
    output_dir: Path = ROOT_DIR / "JAP" / "checkpoints"
    resume_lora: Path | None = None
    epochs: int = 1
    max_steps: int = -1
    batch_size: int = 4
    grad_accum: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    min_duration: float = 0.5
    max_duration: float = 30.0
    val_ratio: float = 0.03
    max_eval_samples: int = 40
    save_steps: int = 500
    eval_steps: int = 500
    log_steps: int = 25
    allowed_categories: set[str] | None = None
    seed: int = 42
    merge_lora: bool = False
    dry_run: bool = False


class JapAsrDataset(Dataset):
    def __init__(self, samples: list[AudioSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> AudioSample:
        return self.samples[idx]


def make_jap_collator(processor: Any, decoder_start_token_id: int):
    tokenizer = processor.tokenizer
    tokenizer.set_prefix_tokens(language="ja", task="transcribe", predict_timestamps=False)

    def collate(batch: list[AudioSample]) -> dict[str, torch.Tensor]:
        audios = [load_audio_16k_mono(s.audio_path) for s in batch]
        feats = processor.feature_extractor(
            audios, sampling_rate=TARGET_SR, return_tensors="pt"
        )
        encoded = tokenizer(
            [s.text for s in batch],
            padding=True,
            truncation=True,
            max_length=448,
            return_tensors="pt",
        )
        # The tokenizer uses the same ID for padding and EOS. Use the attention
        # mask to remove padding, while retaining the real EOS at the end of
        # each transcript so the decoder learns when to stop.
        labels = encoded["input_ids"].masked_fill(encoded["attention_mask"].ne(1), -100)
        if labels.shape[1] > 1 and (labels[:, 0] == decoder_start_token_id).all():
            labels = labels[:, 1:]
        return {
            "input_features": feats["input_features"],
            "labels": labels,
        }

    return collate


@torch.inference_mode()
def evaluate_jap(
    model: torch.nn.Module,
    processor: Any,
    val_samples: list[AudioSample],
    max_samples: int = 40,
) -> dict[str, float]:
    model.eval()
    subset = val_samples[:max_samples]
    refs: list[str] = []
    preds: list[str] = []
    for s in subset:
        audio = load_audio_16k_mono(s.audio_path)
        # Match the test benchmark's VAD segmentation and attention mask.
        pred = _transcribe_jap_audio(model, processor, audio)
        refs.append(s.text)
        preds.append(pred)
    metrics = compute_metrics(refs, preds, lang="JAP")
    model.train()
    result = {
        "val_morph_wer": metrics["morph_wer"],
        "val_cer": metrics["cer"],
        "eval_count": len(subset),
    }
    for group, indices in (
        ("short", [i for i, sample in enumerate(subset) if sample.duration <= 12]),
        ("longer", [i for i, sample in enumerate(subset) if sample.duration > 12]),
    ):
        result[f"{group}_count"] = len(indices)
        if indices:
            grouped = compute_metrics([refs[i] for i in indices], [preds[i] for i in indices], lang="JAP")
            result[f"val_{group}_morph_wer"] = grouped["morph_wer"]
            result[f"val_{group}_cer"] = grouped["cer"]
    return result


def _enable_ckpt(model: torch.nn.Module) -> None:
    model.config.use_cache = False
    if hasattr(model, "activation_checkpointing_enable"):
        try:
            model.activation_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return
        except TypeError:
            pass
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def train_jap(cfg: JapTrainConfig) -> Path | None:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()

    print(f"\n================ [JAP] Kotoba-Whisper-v2.0 LoRA Training ================")
    print(f"Model dir : {cfg.model_dir}")
    print(f"Data dir  : {cfg.data_dir}")

    if not cfg.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {cfg.model_dir}")

    samples, stats = load_samples_from_dir(
        data_dir=cfg.data_dir,
        manifest_path=cfg.manifest_path,
        min_duration=cfg.min_duration,
        max_duration=cfg.max_duration,
        allowed_categories=cfg.allowed_categories,
    )
    print(f"Dataset scan: {stats}")
    if not samples:
        raise RuntimeError(
            f"Không tìm thấy dữ liệu train hợp lệ (0.5s–{cfg.max_duration}s) trong {cfg.data_dir}."
        )

    if cfg.val_manifest_path and cfg.val_manifest_path.exists():
        val_samples, _ = load_samples_from_dir(
            data_dir=cfg.val_manifest_path.parent,
            manifest_path=cfg.val_manifest_path,
            min_duration=cfg.min_duration,
            max_duration=cfg.max_duration,
        )
        train_samples = samples
    else:
        train_samples, val_samples = split_train_val(samples, val_ratio=cfg.val_ratio, seed=cfg.seed)

    total_train_h = sum(s.duration for s in train_samples) / 3600.0
    print(f"Train samples: {len(train_samples):,} ({total_train_h:.2f}h) | Val samples: {len(val_samples):,}")

    if cfg.dry_run:
        print("[DRY RUN] Dữ liệu hợp lệ — dừng trước khi nạp model lên GPU.")
        return None

    run_name = f"kotoba_whisper_lora_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = cfg.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(str(cfg.model_dir), local_files_only=True)
    base_model = WhisperForConditionalGeneration.from_pretrained(
        str(cfg.model_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    base_model.generation_config.max_length = None
    _enable_ckpt(base_model)
    base_model.enable_input_require_grads()

    if cfg.resume_lora and cfg.resume_lora.exists():
        print(f"[JAP] Resuming LoRA adapter weights from: {cfg.resume_lora}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(cfg.resume_lora), is_trainable=True).to("cuda")
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        )
        model = get_peft_model(base_model, lora_cfg).to("cuda")
    model.print_trainable_parameters()

    loader = DataLoader(
        JapAsrDataset(train_samples),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=make_jap_collator(processor, base_model.config.decoder_start_token_id),
        num_workers=0,
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / cfg.grad_accum))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"Training plan: epochs={cfg.epochs}, total_opt_steps={total_steps:,}, "
        f"batch={cfg.batch_size} x accum={cfg.grad_accum} (eff={cfg.batch_size * cfg.grad_accum}), "
        f"lr={cfg.lr}, save_steps={cfg.save_steps}, eval_steps={cfg.eval_steps}, bf16=True",
        flush=True,
    )

    global_step = 0
    best_morph_wer = 999.0
    best_cer = 999.0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def run_val_and_save(tag: str) -> None:
        nonlocal best_morph_wer, best_cer
        eval_res = evaluate_jap(model, processor, val_samples, max_samples=cfg.max_eval_samples)
        mwer = eval_res["val_morph_wer"]
        cer = eval_res["val_cer"]
        print(
            f"  [JAP] Eval ({tag}) | val_morph_wer={mwer*100:.2f}% | val_cer={cer*100:.2f}% "
            f"(on {eval_res['eval_count']} val clips)",
            flush=True,
        )
        for group in ("short", "longer"):
            if eval_res[f"{group}_count"]:
                print(
                    f"    {group}: morph_wer={eval_res[f'val_{group}_morph_wer']*100:.2f}% | "
                    f"cer={eval_res[f'val_{group}_cer']*100:.2f}% | n={eval_res[f'{group}_count']}",
                    flush=True,
                )
        history.append(
            {
                "event": "eval",
                "tag": tag,
                "step": global_step,
                "val_morph_wer": round(mwer, 5),
                "val_cer": round(cer, 5),
                "by_duration": {key: value for key, value in eval_res.items()
                                if "short" in key or "longer" in key},
            }
        )
        if mwer < best_morph_wer:
            best_morph_wer = mwer
            best_cer = cer
            best_dir = run_dir / "best_lora"
            model.save_pretrained(str(best_dir))
            processor.save_pretrained(str(best_dir))

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_count = 0
        log_loss_sum = 0.0
        log_update_count = 0

        for step_idx, batch in enumerate(loader, start=1):
            input_features = batch["input_features"].to("cuda", dtype=torch.bfloat16)
            labels = batch["labels"].to("cuda")

            outputs = model(input_features=input_features, labels=labels)
            loss = outputs.loss / cfg.grad_accum
            loss.backward()
            accum_loss += float(outputs.loss.item())
            micro_count += 1

            is_update = (step_idx % cfg.grad_accum == 0) or (step_idx == len(loader))
            if is_update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_loss = accum_loss / max(micro_count, 1)
                log_loss_sum += avg_loss
                log_update_count += 1
                cur_lr = scheduler.get_last_lr()[0]
                if global_step == 1 or global_step % cfg.log_steps == 0 or global_step == total_steps:
                    elapsed_s = time.perf_counter() - t_start
                    eta_min = ((elapsed_s / global_step) * max(0, total_steps - global_step)) / 60.0
                    vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
                    print(
                        f"  [JAP] ep {epoch}/{cfg.epochs} | step {global_step:,}/{total_steps:,} | "
                        f"loss={avg_loss:.4f} | mean_loss={log_loss_sum/log_update_count:.4f} | "
                        f"lr={cur_lr:.2e} | peak_vram={vram_gib:.2f} GiB | ETA={eta_min:.1f}m",
                        flush=True,
                    )
                    log_loss_sum = 0.0
                    log_update_count = 0
                history.append({"epoch": epoch, "step": global_step, "loss": round(avg_loss, 5), "lr": cur_lr})
                accum_loss = 0.0
                micro_count = 0

                if cfg.save_steps > 0 and global_step % cfg.save_steps == 0 and global_step < total_steps:
                    latest_dir = run_dir / "latest_lora"
                    model.save_pretrained(str(latest_dir))
                    processor.save_pretrained(str(latest_dir))
                if cfg.eval_steps > 0 and global_step % cfg.eval_steps == 0 and global_step < total_steps:
                    run_val_and_save(f"step_{global_step}")

                if cfg.max_steps > 0 and global_step >= cfg.max_steps:
                    break

        run_val_and_save(f"epoch_{epoch}")
        if cfg.max_steps > 0 and global_step >= cfg.max_steps:
            break

    final_dir = run_dir / "final_lora"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))

    if cfg.merge_lora:
        merged_dir = run_dir / "merged_model"
        print(f"[JAP] Merging LoRA adapter into full model -> {merged_dir} ...", flush=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "language": "JAP",
        "elapsed_sec": elapsed,
        "global_steps": global_step,
        "best_val_morph_wer": round(best_morph_wer, 5),
        "best_val_cer": round(best_cer, 5),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "best_lora_dir": str((run_dir / "best_lora").resolve()),
        "final_lora_dir": str(final_dir.resolve()),
        "config": {k: str(v) if isinstance(v, (Path, set)) else v for k, v in asdict(cfg).items()},
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[JAP] Done! Checkpoints saved to: {run_dir} "
        f"(best_val_morph_wer={best_morph_wer*100:.2f}%, best_val_cer={best_cer*100:.2f}%, {elapsed/60:.1f}m)",
        flush=True,
    )

    del model, base_model, processor, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return run_dir
