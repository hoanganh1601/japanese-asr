"""Download pretrained Japanese ASR model from Hugging Face into JAP/models/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    config = json.loads((ROOT_DIR / "JAP/model_config.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Download Japanese ASR model weights from Hugging Face")
    parser.add_argument(
        "--repo",
        type=str,
        default=config["base_model"],
        help="Hugging Face repo ID (default: kotoba-tech/kotoba-whisper-v2.0)",
    )
    parser.add_argument("--revision", help="Override the default model revision")
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Local destination dir (default: JAP/models/<repo_name>)",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    local_dir = args.dir if args.dir is not None else (ROOT_DIR / "JAP" / "models" / args.repo.split("/")[-1])
    local_dir.mkdir(parents=True, exist_ok=True)
    revision = args.revision or (config["base_revision"] if args.repo == config["base_model"] else None)
    print(f"Downloading {args.repo}@{revision or 'main'} -> {local_dir} ...")
    snapshot_download(repo_id=args.repo, revision=revision, local_dir=str(local_dir), max_workers=args.workers)
    files = [p for p in local_dir.rglob("*") if p.is_file() and ".cache" not in p.parts]
    total_gb = sum(p.stat().st_size for p in files) / (1024**3)
    print(f"Done: {len(files)} files, {total_gb:.2f} GiB in {local_dir}")


if __name__ == "__main__":
    main()
