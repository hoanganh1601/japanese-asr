"""Reference autofill must match supplied audio, never just its filename."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audio_references import ReferenceLibrary


class ReferenceTests(unittest.TestCase):
    def test_exact_copy_matches_but_same_name_different_content_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "audio.wav"
            source.write_bytes(b"supplied audio bytes")
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({"id": "sample", "audio_relpath": "audio.wav",
                                            "text": "こんにちは", "category": "short", "duration": 1}), encoding="utf-8")
            lib = ReferenceLibrary(manifest)
            (root / "upload").mkdir()
            upload = root / "upload/audio.wav"
            upload.write_bytes(source.read_bytes())
            self.assertEqual(lib.match_upload(upload)["text"], "こんにちは")
            upload.write_bytes(b"different audio using the same filename")
            self.assertIsNone(lib.match_upload(upload))

    def test_missing_manifest_or_unknown_audio_does_not_invent_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = ReferenceLibrary(Path(tmp) / "missing.jsonl")
            self.assertEqual(lib.choices(), [])
            self.assertIsNone(lib.get("unknown"))
            self.assertIsNone(lib.match_upload(None))


if __name__ == "__main__":
    unittest.main()
