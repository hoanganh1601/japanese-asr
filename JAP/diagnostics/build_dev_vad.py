"""Build a reproducible long-form VAD diagnostic set from held-out YODAS2 clips.

The clips are from the seed-42 row-level validation split used by train_jap.py.
Several clips from one source video are concatenated in chronological segment
order. These are diagnostic composites, not continuous original recordings.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "JAP/train_audio"
OUT_DIR = ROOT / "JAP/dev_vad"
SAMPLE_RATE = 16000
GAP_SEC = 0.25
COUNT = 12


def main() -> None:
    source_rows = [json.loads(line) for line in (TRAIN_DIR / "manifest.jsonl").open(encoding="utf-8")]
    assert len(source_rows) == 52920, "Unexpected source manifest; refusing to change validation split"
    random.Random(42).shuffle(source_rows)
    validation = source_rows[:1000]
    train_ids = {row["id"] for row in source_rows[1000:]}

    by_video = defaultdict(list)
    for row in validation:
        if row.get("source") == "yodas2_ja000":
            video_id = row["orig_id"].rsplit("_", 1)[0]
            by_video[video_id].append(row)

    eligible = [
        (video_id, sorted(rows, key=lambda row: int(row["orig_id"].rsplit("_", 1)[1])))
        for video_id, rows in by_video.items()
        if len(rows) >= 2 and sum(row["duration"] for row in rows) >= 30.0
    ]
    eligible.sort(key=lambda item: (-sum(row["duration"] for row in item[1]), item[0]))
    if len(eligible) < COUNT:
        raise RuntimeError(f"Need {COUNT} source videos, found {len(eligible)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_dir = OUT_DIR / "audio"
    audio_dir.mkdir(exist_ok=True)
    if (OUT_DIR / "manifest.jsonl").exists() or any(audio_dir.iterdir()):
        raise FileExistsError(f"Output already contains data: {OUT_DIR}")

    manifest_rows = []
    gap = np.zeros(round(GAP_SEC * SAMPLE_RATE), dtype=np.float32)
    for index, (video_id, rows) in enumerate(eligible[:COUNT], 1):
        if any(row["id"] in train_ids for row in rows):
            raise AssertionError("Training row appeared in the validation selection")
        parts = []
        for row in rows:
            path = TRAIN_DIR / row["audio_relpath"]
            audio, sr = sf.read(path, dtype="float32", always_2d=False)
            if sr != SAMPLE_RATE or audio.ndim != 1 or audio.size == 0:
                raise ValueError(f"Expected nonempty 16-kHz mono clip: {path}")
            if parts:
                parts.append(gap)
            parts.append(audio)
        audio = np.concatenate(parts)
        sample_id = f"dev_vad_yodas_{index:02d}"
        relpath = f"audio/{sample_id}.wav"
        sf.write(OUT_DIR / relpath, audio, SAMPLE_RATE, subtype="PCM_16")
        manifest_rows.append({
            "id": sample_id,
            "audio_relpath": relpath,
            "text": "。".join(row["text"].strip() for row in rows),
            "duration_sec": round(len(audio) / SAMPLE_RATE, 3),
            "source": "yodas2_ja000_validation_composite",
            "source_video_id": video_id,
            "source_clip_ids": [row["id"] for row in rows],
            "source_orig_ids": [row["orig_id"] for row in rows],
            "gap_sec": GAP_SEC,
            "split_seed": 42,
            "note": "Concatenated held-out clips; not a continuous recording or final test sample",
        })

    with (OUT_DIR / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in manifest_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Created {len(manifest_rows)} diagnostic recordings at {OUT_DIR}")
    print(f"Total audio: {sum(row['duration_sec'] for row in manifest_rows):.1f} sec")


if __name__ == "__main__":
    main()
