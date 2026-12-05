"""Look up supplied audio references; never use model predictions as answers."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "JAP/test_audio/manifest.jsonl"


def file_digest(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ReferenceLibrary:
    def __init__(self, manifest=DEFAULT_MANIFEST):
        self.manifest = Path(manifest).resolve()
        self.rows = {}
        self.by_filename = {}
        self._digests = {}
        if not self.manifest.is_file():
            return
        for line in self.manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            path = (self.manifest.parent / row["audio_relpath"]).resolve()
            if not path.is_file() or not row.get("text", "").strip():
                continue
            if row["id"] in self.rows:
                raise ValueError(f"Duplicate sample ID: {row['id']}")
            item = dict(row, path=str(path))
            self.rows[row["id"]] = item
            self.by_filename.setdefault(path.name, []).append(item)

    def choices(self):
        order = {"short": 0, "medium": 1, "long": 2, "super_long": 3}
        rows = sorted(self.rows.values(), key=lambda r: (order.get(r.get("category"), 4), r["id"]))
        return [(f"{r.get('category', 'audio').upper()} · {r['id']} · {r.get('duration', 0):.1f}s", r["id"]) for r in rows]

    def get(self, sample_id):
        return self.rows.get(sample_id)

    def match_upload(self, filepath):
        if not filepath:
            return None
        upload = Path(filepath)
        candidates = self.by_filename.get(upload.name, [])
        if not candidates or not upload.is_file():
            return None
        incoming = file_digest(upload)
        for row in candidates:
            path = Path(row["path"])
            stat = path.stat()
            cache_key = (str(path), stat.st_mtime_ns, stat.st_size)
            if cache_key not in self._digests:
                self._digests[cache_key] = file_digest(path)
            if incoming == self._digests[cache_key]:
                return row
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "JAP/demo_catalog")
    args = parser.parse_args()
    library = ReferenceLibrary(args.manifest)
    if not library.rows:
        parser.error("No audio/transcript pairs found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, sample_id in library.choices():
        r = library.get(sample_id)
        rows.append({"id": r["id"], "category": r.get("category", ""),
                     "duration_sec": r.get("duration"),
                     "audio_relpath": os.path.relpath(r["path"], args.output_dir.resolve()),
                     "text": r["text"], "reference_origin": str(library.manifest)})
    with (args.output_dir / "audio_transcripts.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "audio_transcripts.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} supplied audio/transcript pairs to {args.output_dir}")


if __name__ == "__main__":
    main()
