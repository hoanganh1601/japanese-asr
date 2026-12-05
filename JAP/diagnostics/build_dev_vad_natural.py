"""Build a benchmark manifest from audio files and matching reviewed .txt transcripts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from asr_data_utils import AUDIO_EXTS, get_audio_duration, normalize_cjk_itn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", type=Path, default=ROOT / "JAP/dev_vad_natural")
    args = parser.parse_args()
    dataset_dir = args.dev_dir.resolve()
    audio_dir = dataset_dir / "audio"
    paths = sorted(
        path for path in audio_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTS
    )
    if not paths:
        parser.error(f"Nạp các cặp audio và .txt cùng tên vào {audio_dir} trước.")

    existing_datasets = [ROOT / "JAP" / key for key in ("train_audio", "test_audio", "dev_vad")]
    rows = []
    ids = set()
    failures = []
    for audio in paths:
        relative = audio.relative_to(dataset_dir)
        clip_id = audio.relative_to(audio_dir).with_suffix("").as_posix()
        companion = audio.with_suffix(".txt")
        if any(audio.resolve().is_relative_to(directory.resolve()) for directory in existing_datasets):
            failures.append(f"{relative}: đường dẫn trỏ vào bộ dữ liệu đã dùng.")
            continue
        if clip_id in ids:
            failures.append(f"{relative}: có nhiều audio dùng chung tên gốc.")
            continue
        if not companion.is_file():
            failures.append(f"{relative}: thiếu {companion.name}.")
            continue
        try:
            text = " ".join(companion.read_text(encoding="utf-8-sig").split())
            if not normalize_cjk_itn(text, "JAP"):
                failures.append(f"{relative}: transcript không có nội dung để chấm.")
                continue
            duration = get_audio_duration(audio)
            if not math.isfinite(duration) or duration <= 0:
                failures.append(f"{relative}: thời lượng không hợp lệ.")
                continue
        except Exception as exc:
            failures.append(f"{relative}: {exc}")
            continue
        ids.add(clip_id)
        rows.append({"id": clip_id, "audio_relpath": relative.as_posix(),
                     "text": text, "duration_sec": round(duration, 3)})

    if failures:
        parser.error("\n".join([f"Có {len(failures)} cặp cần kiểm tra:", *failures]))

    manifest = dataset_dir / "manifest.jsonl"
    with NamedTemporaryFile("w", encoding="utf-8", dir=dataset_dir, delete=False) as out:
        temporary = Path(out.name)
        try:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.close()
            temporary.replace(manifest)
        finally:
            temporary.unlink(missing_ok=True)
    total_min = sum(row["duration_sec"] for row in rows) / 60
    print(f"Đã tạo {manifest} · {len(rows)} file · {total_min:.2f} phút")


if __name__ == "__main__":
    main()
