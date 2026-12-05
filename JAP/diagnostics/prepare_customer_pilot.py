"""Validate reviewed Japanese customer clips and write train/validation manifests."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from asr_data_utils import AUDIO_EXTS, TARGET_SR, load_audio_16k_mono, normalize_cjk_itn


def collect(split_dir: Path) -> list[dict]:
    audio_dir = split_dir / "audio"
    rows = []
    ids = set()
    for path in sorted(audio_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTS:
            continue
        relative = path.relative_to(audio_dir)
        if len(relative.parts) < 2:
            raise ValueError(f"{path}: expected audio/<source_recording_id>/<clip>.")
        if not path.resolve().is_relative_to(audio_dir.resolve()):
            raise ValueError(f"{path}: audio resolves outside its split.")
        clip_id = relative.with_suffix("").as_posix()
        if clip_id in ids:
            raise ValueError(f"{path}: duplicate clip ID {clip_id}.")
        transcript_path = path.with_suffix(".txt")
        if not transcript_path.is_file():
            raise ValueError(f"{path}: missing {transcript_path.name}.")
        transcript = " ".join(transcript_path.read_text(encoding="utf-8-sig").split())
        if not normalize_cjk_itn(transcript, "JAP"):
            raise ValueError(f"{transcript_path}: empty transcript.")
        audio = load_audio_16k_mono(path)
        duration = len(audio) / TARGET_SR
        if not 0.5 <= duration <= 30 or not np.isfinite(audio).all() or not audio.any():
            raise ValueError(f"{path}: expected finite, non-silent audio of 0.5–30 seconds.")
        rows.append({
            "id": clip_id,
            "source_recording": relative.parts[0],
            "language": "ja",
            "audio_relpath": path.relative_to(split_dir).as_posix(),
            "text": transcript,
            "duration": duration,
            "audio_sha256_16k_mono": sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest(),
        })
        ids.add(clip_id)
    if not rows:
        raise ValueError(f"{audio_dir}: add reviewed audio/.txt pairs grouped by source recording.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "JAP/customer_finetune")
    args = parser.parse_args()
    splits = {}
    seen_audio = {}
    try:
        for split in ("train", "val"):
            splits[split] = collect(args.data_dir / split)
            for row in splits[split]:
                digest = row["audio_sha256_16k_mono"]
                label = f"{split}/{row['audio_relpath']}"
                if digest in seen_audio:
                    raise ValueError(f"Duplicate audio: {seen_audio[digest]} and {label}.")
                seen_audio[digest] = label
        shared_sources = {r["source_recording"] for r in splits["train"]} & {
            r["source_recording"] for r in splits["val"]
        }
        if shared_sources:
            raise ValueError(f"Source recordings in both splits: {', '.join(sorted(shared_sources))}.")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    for split, rows in splits.items():
        path = args.data_dir / split / "manifest.jsonl"
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            try:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        hours = sum(row["duration"] for row in rows) / 3600
        print(f"{split}: {len(rows)} clips · {hours:.3f} h · {path}")


if __name__ == "__main__":
    main()
