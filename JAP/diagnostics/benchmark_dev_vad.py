"""Measure Japanese ASR and optionally trace the decoded VAD chunks."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import jiwer
import torch
from peft import PeftModel
from transformers import AutoProcessor, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_asr
from asr_data_utils import (
    TARGET_SR,
    load_audio_16k_mono,
    normalize_cjk_itn,
    segment_audio_vad_spans,
    tokenize_morphemes,
)

ADAPTER = ROOT / "JAP/checkpoints/kotoba_whisper_lora_20261202_121448/best_lora"
REPEATED_TEXT = re.compile(r"(\S{1,8}?)\1{7,}")


def decoding_issue(text: str) -> str | None:
    if "\ufffd" in text:
        return "replacement_character"
    if any(len(match[0]) >= 16 for match in REPEATED_TEXT.finditer(text)):
        return "repeated_text"
    return None


def edit_counts(alignment):
    return Counter(
        reference=alignment.hits + alignment.substitutions + alignment.deletions,
        substitutions=alignment.substitutions,
        insertions=alignment.insertions,
        deletions=alignment.deletions,
    )


def error_pct(counts):
    errors = counts["substitutions"] + counts["insertions"] + counts["deletions"]
    return round(100 * errors / counts["reference"], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with id, audio_relpath and text")
    parser.add_argument("--chunk-sec", type=int, choices=(14, 18), required=True)
    parser.add_argument("--pad-sec", type=float, default=0.15,
                        help="Seconds of audio kept on each side of a detected speech segment (default: 0.15)")
    parser.add_argument("--num-beams", type=int, choices=(1, 3), default=1)
    model_choice = parser.add_mutually_exclusive_group()
    model_choice.add_argument("--base", action="store_true", help="Evaluate the original Kotoba model without LoRA")
    model_choice.add_argument("--adapter", type=Path, help="Override the default LoRA checkpoint")
    parser.add_argument("--ids", nargs="+", help="Score only these manifest IDs")
    parser.add_argument("--trace-chunks", action="store_true", help="Include VAD times and chunk text in the JSON")
    parser.add_argument("--retry-broken", action="store_true",
                        help="Try the other beam size on chunks with corrupted or highly repetitive text")
    parser.add_argument("--repair-repetitions", action="store_true",
                        help="Check extra LoRA repetitions against the Kotoba base decode")
    parser.add_argument("--chunk-batch-size", type=int, default=8, help="Number of audio chunks per GPU batch")
    parser.add_argument("--output", type=Path, required=True, help="JSON result file")
    args = parser.parse_args()
    if not 0 <= args.pad_sec <= 1:
        parser.error("--pad-sec must be between 0 and 1 second")
    if args.chunk_batch_size < 1:
        parser.error("--chunk-batch-size must be positive")
    if args.base and args.repair_repetitions:
        parser.error("--repair-repetitions requires a LoRA adapter")

    manifest = args.manifest.resolve()
    if not manifest.is_file():
        parser.error(
            f"Manifest file not found: {manifest}. "
            "Pass --manifest a JSONL file with id, audio_relpath, and text."
        )
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        parser.error("The manifest must contain at least one row and unique IDs.")
    if args.ids:
        unknown = set(args.ids).difference(row["id"] for row in rows)
        if unknown:
            parser.error(f"Unknown manifest IDs: {', '.join(sorted(unknown))}")
        selected = set(args.ids)
        rows = [row for row in rows if row["id"] in selected]
    samples = []
    for row in rows:
        path = (manifest.parent / row["audio_relpath"]).resolve()
        if not path.is_file():
            parser.error(f"Audio file missing for {row['id']}: {path}")
        ref_chars = normalize_cjk_itn(row["text"], "JAP")
        ref_morphs = " ".join(tokenize_morphemes(row["text"], "JAP", itn=True))
        if not ref_chars or not ref_morphs:
            parser.error(f"Empty reference after normalization for {row['id']}")
        samples.append((row, path, ref_chars, ref_morphs))

    if not torch.cuda.is_available():
        parser.error("CUDA is required by the JAP benchmark transcription pipeline.")
    adapter = (args.adapter or ADAPTER).resolve() if not args.base else None
    if adapter and not (adapter / "adapter_model.safetensors").is_file():
        parser.error(f"Adapter weights missing: {adapter}")
    config = json.loads((ROOT / "JAP/model_config.json").read_text(encoding="utf-8"))
    model_dir = ROOT / "JAP" / config["local_model_dir"]
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    base_model = WhisperForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True
    )
    base_model.generation_config.max_length = None
    base_model.generation_config.num_beams = args.num_beams
    model = PeftModel.from_pretrained(base_model, str(adapter)) if adapter else base_model
    model = model.to("cuda").eval()

    warmup = load_audio_16k_mono(samples[0][1])[: 24 * TARGET_SR]
    warmup_spans = segment_audio_vad_spans(warmup, args.chunk_sec, args.pad_sec)
    benchmark_asr._decode_jap_chunks(
        model, processor, [warmup[start:end] for start, end in warmup_spans], args.chunk_batch_size
    )
    torch.cuda.synchronize()

    file_results = []
    total_morphs = Counter()
    total_chars = Counter()
    for index, (row, path, ref_chars, ref_morphs) in enumerate(samples, 1):
        audio = load_audio_16k_mono(path)
        if not audio.size:
            raise ValueError(f"Empty audio: {path}")
        audio_sec = len(audio) / TARGET_SR
        started = perf_counter()
        spans = segment_audio_vad_spans(audio, args.chunk_sec, args.pad_sec)
        chunks = [audio[start:end] for start, end in spans]
        texts = benchmark_asr._decode_jap_chunks(model, processor, chunks, args.chunk_batch_size)
        issues = [decoding_issue(text) for text in texts] if args.trace_chunks or args.retry_broken else []
        retries = {}
        if args.retry_broken:
            flagged = [i for i, issue in enumerate(issues) if issue]
            if flagged:
                retry_beams = 1 if args.num_beams == 3 else 3
                alternatives = benchmark_asr._decode_jap_chunks(
                    model, processor, [chunks[i] for i in flagged], args.chunk_batch_size, num_beams=retry_beams
                )
                for i, alternative in zip(flagged, alternatives, strict=True):
                    accepted = bool(alternative and not decoding_issue(alternative))
                    retries[i] = {"beams": retry_beams, "first_text": texts[i],
                                  "retry_text": alternative, "accepted": accepted}
                    if accepted:
                        texts[i] = alternative
        repaired = []
        if args.repair_repetitions:
            repaired = benchmark_asr._repair_jap_chunk_repetitions(
                model, processor, chunks, texts, num_beams=args.num_beams, chunk_batch_size=args.chunk_batch_size
            )
        prediction = "".join(texts)
        torch.cuda.synchronize()
        infer_sec = perf_counter() - started

        pred_chars = normalize_cjk_itn(prediction, "JAP")
        pred_morphs = " ".join(tokenize_morphemes(prediction, "JAP", itn=True))
        morphs = edit_counts(jiwer.process_words(ref_morphs, pred_morphs))
        chars = edit_counts(jiwer.process_characters(ref_chars, pred_chars))
        total_morphs.update(morphs)
        total_chars.update(chars)
        result = {
            "id": row["id"], "ref": row["text"], "pred": prediction,
            "audio_sec": audio_sec, "infer_sec": infer_sec,
            "morph_edits": morphs, "char_edits": chars,
        }
        if args.trace_chunks:
            result["chunks"] = [
                {
                    "index": i + 1, "start_sec": round(start / TARGET_SR, 3),
                    "end_sec": round(end / TARGET_SR, 3), "text": text,
                    "initial_issue": issue, "retry": retries.get(i),
                }
                for i, ((start, end), text, issue) in enumerate(zip(spans, texts, issues, strict=True))
            ]
        if args.retry_broken:
            result["retried_chunks"] = len(retries)
            result["accepted_retries"] = sum(retry["accepted"] for retry in retries.values())
        if args.repair_repetitions:
            result["repaired_chunks"] = [i + 1 for i in repaired]
        file_results.append(result)
        print(f"[{index}/{len(samples)}] {row['id']}  RTF={infer_sec / audio_sec:.4f}", flush=True)

    audio_sec = sum(row["audio_sec"] for row in file_results)
    infer_sec = sum(row["infer_sec"] for row in file_results)
    overall = {
        "files": len(file_results),
        "audio_sec": round(audio_sec, 2),
        "infer_sec": round(infer_sec, 2),
        "rtf": round(infer_sec / audio_sec, 4),
        "itn_morph_wer_pct": error_pct(total_morphs),
        "itn_cer_pct": error_pct(total_chars),
        "morph_edits": total_morphs,
        "char_edits": total_chars,
    }
    report = {
        "manifest": str(manifest), "adapter": str(adapter) if adapter else None,
        "chunk_sec": args.chunk_sec, "pad_sec": args.pad_sec, "num_beams": args.num_beams,
        "chunk_batch_size": args.chunk_batch_size, "retry_broken": args.retry_broken,
        "repair_repetitions": args.repair_repetitions,
        "overall": overall, "predictions": file_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
