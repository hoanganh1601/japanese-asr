"""
Comprehensive ASR Benchmark Engine for CHN (Qwen3-ASR-1.7B-hf) and JAP (kotoba-whisper-v2.0).

Evaluates test_audio/manifest.jsonl across short / medium / long / super_long using:
- Silero VAD (ONNX) chunking automatically for audio > 25s (long & super_long).
- Morph-WER (MeCab+UniDic for JAP, Jieba for CHN) — whitespace-free & cabin-faithful.
- CER (Character Error Rate) — international paper/leaderboard comparison standard.
- RTF (Real-Time Factor) & average latency.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import sys
import time
from functools import partial
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from rich.console import Console
from rich.table import Table
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    WhisperForConditionalGeneration,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import (
    TARGET_SR,
    compute_metrics,
    load_audio_16k_mono,
    segment_audio_vad,
)
from jap_repetition import has_repeated_jap_item, repair_jap_repeated_items

console = Console()


def _transcribe_qwen3_audio(
    model: Any,
    processor: Any,
    audio_16k,
    lang_name: str = "Chinese",
    chunk_batch_size: int = 4,
    max_new_tokens: int = 384,
) -> str:
    chunks = segment_audio_vad(audio_16k, max_chunk_sec=22.0)
    parts: list[str] = []
    for i in range(0, len(chunks), chunk_batch_size):
        sub = chunks[i : i + chunk_batch_size]
        try:
            inputs = processor.apply_transcription_request(
                audio=sub, language=[lang_name] * len(sub)
            ).to("cuda", torch.bfloat16)
            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            txts = processor.decode(gen_ids, return_format="transcription_only")
            for t in txts:
                if t.strip():
                    parts.append(t.strip())
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for ch in sub:
                inputs = processor.apply_transcription_request(
                    audio=ch, language=lang_name
                ).to("cuda", torch.bfloat16)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
                gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
                t = processor.decode(gen_ids, return_format="transcription_only")[0].strip()
                if t:
                    parts.append(t)
    return "".join(parts)


def _transcribe_chn_audio(model: Any, processor: Any, audio_16k, chunk_batch_size: int = 4) -> str:
    return _transcribe_qwen3_audio(
        model, processor, audio_16k, lang_name="Chinese", chunk_batch_size=chunk_batch_size, max_new_tokens=256
    )


def _transcribe_jap_qwen3_audio(model: Any, processor: Any, audio_16k, chunk_batch_size: int = 4) -> str:
    return _transcribe_qwen3_audio(
        model, processor, audio_16k, lang_name="Japanese", chunk_batch_size=chunk_batch_size, max_new_tokens=384
    )


def _transcribe_jap_audio(
    model: Any, processor: Any, audio_16k, chunk_batch_size: int = 8,
    short_num_beams: int | None = None,
) -> str:
    # Apply the optional decoding change to whole short recordings only. Long
    # recordings keep their existing decoding even though VAD makes short chunks.
    num_beams = None
    if short_num_beams is not None and len(audio_16k) <= 12 * TARGET_SR:
        if short_num_beams < 1:
            raise ValueError("short_num_beams must be positive")
        num_beams = short_num_beams
    # Kotoba-Whisper v2.0 (2-layer distilled decoder) performs best on <=15s chunks
    chunks = segment_audio_vad(audio_16k, max_chunk_sec=14.0)
    return "".join(_decode_jap_chunks(model, processor, chunks, chunk_batch_size, num_beams=num_beams))


def _decode_jap_chunks(
    model: Any, processor: Any, chunks, chunk_batch_size: int = 8,
    *, num_beams: int | None = None,
) -> list[str]:
    """Decode ordered VAD chunks while retaining blank outputs and their positions."""
    generate_kwargs = {} if num_beams is None else {"num_beams": num_beams}
    parts: list[str] = []
    for i in range(0, len(chunks), chunk_batch_size):
        sub = chunks[i : i + chunk_batch_size]
        try:
            inputs = processor(
                sub, sampling_rate=TARGET_SR, return_tensors="pt", return_attention_mask=True
            ).to("cuda", torch.bfloat16)
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    language="ja",
                    task="transcribe",
                    max_length=None,
                    max_new_tokens=384,
                    **generate_kwargs,
                )
            txts = processor.batch_decode(
                out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            parts.extend(t.strip() for t in txts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for ch in sub:
                inputs = processor(ch, sampling_rate=TARGET_SR, return_tensors="pt").to(
                    "cuda", torch.bfloat16
                )
                with torch.inference_mode():
                    out_ids = model.generate(
                        **inputs,
                        language="ja",
                        task="transcribe",
                        max_length=None,
                        max_new_tokens=384,
                        **generate_kwargs,
                    )
                t = processor.batch_decode(
                    out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0].strip()
                parts.append(t)
    return parts


def _repair_jap_chunk_repetitions(
    model: Any, processor: Any, chunks, texts: list[str], *,
    num_beams: int, chunk_batch_size: int = 8, base_texts: list[str] | None = None,
) -> list[int]:
    """Check candidate chunks against Kotoba base and return the repaired indices."""
    indices = [i for i, text in enumerate(texts) if has_repeated_jap_item(text)]
    if not indices:
        return []
    if base_texts is None:
        with model.disable_adapter():
            candidates = _decode_jap_chunks(
                model, processor, [chunks[i] for i in indices], chunk_batch_size, num_beams=num_beams
            )
    else:
        candidates = [base_texts[i] for i in indices]
    repaired = []
    for i, candidate in zip(indices, candidates, strict=True):
        fixed = repair_jap_repeated_items(texts[i], candidate)
        if fixed != texts[i]:
            texts[i] = fixed
            repaired.append(i)
    return repaired


def run_benchmark(
    lang: str,
    lora_path: Path | None = None,
    tag: str = "eval",
    categories: list[str] | None = None,
    max_per_category: int = 0,
    output_dir: Path | None = None,
    model_override: str | None = None,
    jap_short_num_beams: int | None = None,
) -> dict[str, Any]:
    lang = lang.upper()
    assert lang in {"CHN", "JAP"}

    folder = ROOT_DIR / lang
    cfg = json.loads((folder / "model_config.json").read_text(encoding="utf-8"))
    use_qwen3 = (lang == "CHN") or (model_override == "qwen3_asr")
    if model_override == "qwen3_asr":
        chn_cfg = json.loads((ROOT_DIR / "CHN" / "model_config.json").read_text(encoding="utf-8"))
        model_dir = ROOT_DIR / "CHN" / chn_cfg["local_model_dir"]
        model_display = chn_cfg["base_model"]
    else:
        model_dir = folder / cfg["local_model_dir"]
        model_display = cfg["base_model"]

    test_dir = folder / cfg.get("test_audio_dir", "test_audio")
    manifest_path = test_dir / "manifest.jsonl"

    all_recs = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cat_order = categories or ["short", "medium", "long", "super_long"]

    selected: list[dict[str, Any]] = []
    by_cat_tmp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_recs:
        c = r.get("category", "unknown")
        if c in cat_order:
            by_cat_tmp[c].append(r)
    for c in cat_order:
        items = by_cat_tmp.get(c, [])
        if max_per_category > 0:
            items = items[:max_per_category]
        selected.extend(items)

    print(
        f"\n================ [{lang}] Benchmark ({tag}) | Model={model_display} | {len(selected)} files | "
        f"LoRA={lora_path if lora_path else 'BASE'} ================",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    if use_qwen3:
        base_model = AutoModelForMultimodalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, local_files_only=True
        )
    else:
        base_model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, local_files_only=True
        )
        base_model.generation_config.max_length = None

    if lora_path is not None and lora_path.exists():
        model = PeftModel.from_pretrained(base_model, str(lora_path)).to("cuda").eval()
    else:
        model = base_model.to("cuda").eval()

    if use_qwen3:
        transcribe_fn = _transcribe_chn_audio if lang == "CHN" else _transcribe_jap_qwen3_audio
    else:
        transcribe_fn = partial(_transcribe_jap_audio, short_num_beams=jap_short_num_beams)

    bench_dir = output_dir if output_dir is not None else (folder / "benchmarks")
    bench_dir.mkdir(parents=True, exist_ok=True)
    live_preds_path = bench_dir / f"preds_{lang.lower()}_{tag}_live.jsonl"

    cached_by_id: dict[str, dict[str, Any]] = {}
    if live_preds_path.exists():
        for line in live_preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pr = json.loads(line)
                cached_by_id[pr["id"]] = pr
        if cached_by_id:
            print(f"  [{lang}/{tag}] Resuming from {len(cached_by_id)} cached predictions in {live_preds_path.name}", flush=True)

    preds_records: list[dict[str, Any]] = []
    refs_by_cat: dict[str, list[str]] = collections.defaultdict(list)
    preds_by_cat: dict[str, list[str]] = collections.defaultdict(list)
    dur_by_cat: dict[str, float] = collections.defaultdict(float)
    inf_by_cat: dict[str, float] = collections.defaultdict(float)

    t_all = time.perf_counter()
    with live_preds_path.open("a", encoding="utf-8") as live_fh:
        for idx, rec in enumerate(selected, start=1):
            rec_id = rec["id"]
            cat = rec["category"]
            ref = rec["text"]

            if rec_id in cached_by_id:
                old_pr = cached_by_id[rec_id]
                pred = old_pr["pred"]
                audio_dur = float(old_pr["duration"])
                inf_s = float(old_pr["infer_sec"])
                m_one = compute_metrics([ref], [pred], lang=lang)
                pr = {
                    "id": rec_id,
                    "category": cat,
                    "duration": round(audio_dur, 2),
                    "infer_sec": round(inf_s, 3),
                    "rtf": round(inf_s / max(audio_dur, 0.01), 4),
                    "morph_wer": round(m_one["morph_wer"], 5),
                    "cer": round(m_one["cer"], 5),
                    "itn_morph_wer": round(m_one["itn_morph_wer"], 5),
                    "itn_cer": round(m_one["itn_cer"], 5),
                    "ref": ref,
                    "pred": pred,
                }
            else:
                wav_path = test_dir / rec["audio_relpath"]
                audio = load_audio_16k_mono(wav_path)
                audio_dur = len(audio) / TARGET_SR

                t0 = time.perf_counter()
                pred = transcribe_fn(model, processor, audio)
                inf_s = time.perf_counter() - t0
                m_one = compute_metrics([ref], [pred], lang=lang)
                pr = {
                    "id": rec_id,
                    "category": cat,
                    "duration": round(audio_dur, 2),
                    "infer_sec": round(inf_s, 3),
                    "rtf": round(inf_s / max(audio_dur, 0.01), 4),
                    "morph_wer": round(m_one["morph_wer"], 5),
                    "cer": round(m_one["cer"], 5),
                    "itn_morph_wer": round(m_one["itn_morph_wer"], 5),
                    "itn_cer": round(m_one["itn_cer"], 5),
                    "ref": ref,
                    "pred": pred,
                }
                live_fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
                live_fh.flush()

            refs_by_cat[cat].append(ref)
            preds_by_cat[cat].append(pred)
            dur_by_cat[cat] += audio_dur
            inf_by_cat[cat] += inf_s
            preds_records.append(pr)

            if idx == 1 or idx % 10 == 0 or idx == len(selected):
                print(
                    f"  [{lang}/{tag}] {idx:3d}/{len(selected)} | {rec_id:<18} ({audio_dur:5.1f}s -> {inf_s:4.1f}s) | "
                    f"Raw MWER={m_one['morph_wer']*100:5.2f}% | ITN MWER={m_one['itn_morph_wer']*100:5.2f}% | ITN CER={m_one['itn_cer']*100:5.2f}%",
                    flush=True,
                )

    # Aggregate metrics per category and overall
    summary_by_cat: dict[str, dict[str, Any]] = {}
    all_refs: list[str] = []
    all_preds: list[str] = []
    tot_audio_s = 0.0
    tot_inf_s = 0.0

    for c in cat_order:
        if not refs_by_cat[c]:
            continue
        m = compute_metrics(refs_by_cat[c], preds_by_cat[c], lang=lang)
        a_s = dur_by_cat[c]
        i_s = inf_by_cat[c]
        summary_by_cat[c] = {
            "files": len(refs_by_cat[c]),
            "audio_min": round(a_s / 60.0, 2),
            "morph_wer_pct": round(m["morph_wer"] * 100.0, 2),
            "cer_pct": round(m["cer"] * 100.0, 2),
            "itn_morph_wer_pct": round(m["itn_morph_wer"] * 100.0, 2),
            "itn_cer_pct": round(m["itn_cer"] * 100.0, 2),
            "rtf": round(i_s / max(a_s, 0.01), 4),
        }
        all_refs.extend(refs_by_cat[c])
        all_preds.extend(preds_by_cat[c])
        tot_audio_s += a_s
        tot_inf_s += i_s

    overall_m = compute_metrics(all_refs, all_preds, lang=lang)
    overall = {
        "files": len(all_refs),
        "audio_min": round(tot_audio_s / 60.0, 2),
        "morph_wer_pct": round(overall_m["morph_wer"] * 100.0, 2),
        "cer_pct": round(overall_m["cer"] * 100.0, 2),
        "itn_morph_wer_pct": round(overall_m["itn_morph_wer"] * 100.0, 2),
        "itn_cer_pct": round(overall_m["itn_cer"] * 100.0, 2),
        "rtf": round(tot_inf_s / max(tot_audio_s, 0.01), 4),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }

    report = {
        "language": lang,
        "tag": tag,
        "jap_short_num_beams": jap_short_num_beams,
        "model": model_display,
        "lora_path": str(lora_path) if lora_path else None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "by_category": summary_by_cat,
    }

    # Save final timestamped artifacts
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = bench_dir / f"bench_{tag}_{ts}.json"
    preds_path = bench_dir / f"preds_{tag}_{ts}.jsonl"
    md_path = bench_dir / f"report_{tag}_{ts}.md"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with preds_path.open("w", encoding="utf-8") as f:
        for pr in preds_records:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    md_lines = [
        f"# Benchmark Report — {lang} ({tag})",
        f"- **Model:** `{model_display}`",
        f"- **LoRA:** `{lora_path or 'None (Base)'}`",
        f"- **Date:** {report['timestamp']}",
        "",
        "| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c, vals in summary_by_cat.items():
        md_lines.append(
            f"| `{c}` | {vals['files']} | {vals['audio_min']:.2f} | {vals['morph_wer_pct']:.2f}% | {vals['cer_pct']:.2f}% | **{vals['itn_morph_wer_pct']:.2f}%** | **{vals['itn_cer_pct']:.2f}%** | {vals['rtf']:.4f} |"
        )
    md_lines.append(
        f"| **OVERALL** | **{overall['files']}** | **{overall['audio_min']:.2f}** | **{overall['morph_wer_pct']:.2f}%** | **{overall['cer_pct']:.2f}%** | **{overall['itn_morph_wer_pct']:.2f}%** | **{overall['itn_cer_pct']:.2f}%** | **{overall['rtf']:.4f}** |"
    )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["report_md"] = str(md_path)
    report["report_json"] = str(json_path)

    # Rewrite live log cleanly with latest ref & ITN scores
    with live_preds_path.open("w", encoding="utf-8") as f:
        for pr in preds_records:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    # Pretty console table
    tbl = Table(title=f"[{lang}] Benchmark Results ({tag} | {model_display})", show_lines=True)
    tbl.add_column("Category", style="bold cyan")
    tbl.add_column("Files", justify="right")
    tbl.add_column("Audio (min)", justify="right")
    tbl.add_column("Raw MWER", justify="right")
    tbl.add_column("Raw CER", justify="right")
    tbl.add_column("ITN MWER", justify="right", style="bold yellow")
    tbl.add_column("ITN CER", justify="right", style="bold green")
    tbl.add_column("RTF", justify="right")
    for c, vals in summary_by_cat.items():
        tbl.add_row(
            c,
            str(vals["files"]),
            f"{vals['audio_min']:.2f}",
            f"{vals['morph_wer_pct']:.2f}%",
            f"{vals['cer_pct']:.2f}%",
            f"{vals['itn_morph_wer_pct']:.2f}%",
            f"{vals['itn_cer_pct']:.2f}%",
            f"{vals['rtf']:.4f}",
        )
    tbl.add_row(
        "OVERALL",
        str(overall["files"]),
        f"{overall['audio_min']:.2f}",
        f"{overall['morph_wer_pct']:.2f}%",
        f"{overall['cer_pct']:.2f}%",
        f"{overall['itn_morph_wer_pct']:.2f}%",
        f"{overall['itn_cer_pct']:.2f}%",
        f"{overall['rtf']:.4f}",
        style="bold",
    )
    console.print(tbl)
    console.print(f"[dim]Saved report: {md_path}[/dim]")

    del model, base_model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return report


def write_combined_summary(results: dict[str, dict[str, Any]], out_path: Path) -> Path:
    lines = [
        "# JAPxCHN — Tổng hợp Benchmark (Raw & ITN Morph-WER / CER)",
        f"- **Cập nhật:** {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| Ngôn ngữ | Model | Giai đoạn | Category | Files | Raw MWER | Raw CER | ITN MWER | ITN CER | RTF |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lang, stages in results.items():
        for stage_name, rep in stages.items():
            mname = rep.get("model", "")
            for c, vals in rep["by_category"].items():
                itn_w = vals.get("itn_morph_wer_pct", vals["morph_wer_pct"])
                itn_c = vals.get("itn_cer_pct", vals["cer_pct"])
                lines.append(
                    f"| **{lang}** | `{mname}` | `{stage_name}` | `{c}` | {vals['files']} | {vals['morph_wer_pct']:.2f}% | {vals['cer_pct']:.2f}% | {itn_w:.2f}% | {itn_c:.2f}% | {vals['rtf']:.4f} |"
                )
            ov = rep["overall"]
            itn_w = ov.get("itn_morph_wer_pct", ov["morph_wer_pct"])
            itn_c = ov.get("itn_cer_pct", ov["cer_pct"])
            lines.append(
                f"| **{lang}** | `{mname}` | **`{stage_name}`** | **OVERALL** | **{ov['files']}** | **{ov['morph_wer_pct']:.2f}%** | **{ov['cer_pct']:.2f}%** | **{itn_w:.2f}%** | **{itn_c:.2f}%** | **{ov['rtf']:.4f}** |"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CHN & JAP ASR models (Raw & ITN Morph-WER / CER)")
    parser.add_argument("--lang", choices=["CHN", "JAP", "BOTH", "chn", "jap", "both"], required=True)
    parser.add_argument("--lora-path", type=Path, default=None, help="Đường dẫn adapter LoRA (bỏ trống để chấm Base model)")
    parser.add_argument("--model-override", choices=["qwen3_asr"], default=None, help="Chạy chéo model Qwen3-ASR trên JAP")
    parser.add_argument("--tag", type=str, default="eval")
    parser.add_argument("--jap-short-num-beams", type=int, choices=[1, 3], default=None,
                        help="Optional Kotoba beam count for whole recordings <=12 sec")
    parser.add_argument("--categories", type=str, default="short,medium,long,super_long")
    parser.add_argument("--max-per-category", type=int, default=0, help="0 = chấm toàn bộ 80 file mỗi nhóm")
    args = parser.parse_args()

    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    langs = ["CHN", "JAP"] if args.lang.upper() == "BOTH" else [args.lang.upper()]
    all_res: dict[str, dict[str, Any]] = {}
    for lang in langs:
        rep = run_benchmark(
            lang=lang,
            lora_path=args.lora_path,
            tag=args.tag,
            categories=cats,
            max_per_category=args.max_per_category,
            model_override=args.model_override,
            jap_short_num_beams=args.jap_short_num_beams,
        )
        all_res[lang] = {args.tag: rep}
    summary_p = write_combined_summary(all_res, ROOT_DIR / "benchmark_summary.md")
    print(f"\nCombined summary saved to: {summary_p}")


if __name__ == "__main__":
    main()
