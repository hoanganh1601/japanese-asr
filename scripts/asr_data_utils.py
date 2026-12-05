"""
Shared dataset loading, audio preprocessing, Silero VAD chunking, and
Morph-WER + CER evaluation utilities for CHN and JAP ASR pipelines.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import re
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import jiwer
import numpy as np
import soundfile as sf
import torch

TARGET_SR = 16000
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"}
PUNCT_SPACE_RE = re.compile(
    r"[\s。、，,．.！!？?：:；;「」『』（）()\[\]【】\"'“”‘’—\-…·・/\\~～`´^°|]+"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
JAP_FURIGANA_RE = re.compile(r"(?<=[\u4e00-\u9fff0-9a-zA-Z々ヶ])[\(（][ぁ-んァ-ヶー]{1,12}[\)）]")
ITN_PUNCT_SPACE_RE = re.compile(
    r"(?:(?<!\d)\.(?!\d)|[\s。、，,．！!？?：:；;「」『』（）()\[\]【】\"'“”‘’—\-…·・/\\~～`´^°|])+"
)

_JA_TAGGER = None
_JIEBA_READY = False
_VAD_MODEL = None


@dataclass
class AudioSample:
    id: str
    audio_path: Path
    text: str
    duration: float
    category: str = "train"


def get_audio_duration(path: Path) -> float:
    """Fast duration lookup via soundfile (fallback PyAV for non-WAV formats)."""
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        container = av.open(str(path))
        dur = float(container.duration / av.time_base) if container.duration else 0.0
        container.close()
        return dur


def load_audio_16k_mono(path: Path) -> np.ndarray:
    """Load any supported audio file as 16kHz mono float32 numpy array."""
    if path.suffix.lower() in {".wav", ".flac"}:
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1, dtype=np.float32)
            if sr == TARGET_SR:
                return data
        except Exception:
            pass

    container = av.open(str(path))
    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="mono", rate=TARGET_SR
    )
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


def _resolve_audio_path(base_dir: Path, rec: dict[str, Any], check_exists: bool = True) -> Path | None:
    rel = rec.get("audio_relpath") or rec.get("audio") or rec.get("file") or rec.get("path")
    abs_p = rec.get("audio_filepath")
    if rel:
        p = Path(str(rel))
        cand = p if p.is_absolute() else (base_dir / p)
        if not check_exists or cand.is_file():
            return cand
    if abs_p:
        cand = Path(str(abs_p))
        if not check_exists or cand.is_file():
            return cand
    return None


def load_samples_from_dir(
    data_dir: Path,
    manifest_path: Path | None = None,
    min_duration: float = 0.5,
    max_duration: float = 30.0,
    allowed_categories: set[str] | None = None,
    verify_files: bool = False,
) -> tuple[list[AudioSample], dict[str, int]]:
    """
    Load training/eval samples from:
      1. Explicit manifest_path (.jsonl or .csv)
      2. data_dir/manifest.jsonl or data_dir/manifest.csv
      3. Paired audio files (*.wav/*.mp3/*.flac/*.m4a) with matching *.txt files inside data_dir
    """
    stats = {
        "total_found": 0,
        "kept": 0,
        "skipped_missing": 0,
        "skipped_empty_text": 0,
        "skipped_duration": 0,
        "skipped_category": 0,
    }
    raw_records: list[dict[str, Any]] = []
    base_dir = data_dir.resolve()

    resolved_manifest: Path | None = None
    if manifest_path is not None:
        resolved_manifest = manifest_path.resolve()
        base_dir = resolved_manifest.parent
    elif (base_dir / "manifest.jsonl").exists():
        resolved_manifest = base_dir / "manifest.jsonl"
    elif (base_dir / "manifest.csv").exists():
        resolved_manifest = base_dir / "manifest.csv"

    if resolved_manifest is not None:
        if resolved_manifest.suffix.lower() == ".jsonl":
            with resolved_manifest.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        raw_records.append(json.loads(line))
        elif resolved_manifest.suffix.lower() == ".csv":
            with resolved_manifest.open("r", encoding="utf-8-sig", newline="") as f:
                raw_records.extend(csv.DictReader(f))
        else:
            raise ValueError(f"Unsupported manifest format: {resolved_manifest}")
    else:
        for p in sorted(base_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                txt_path = p.with_suffix(".txt")
                if txt_path.exists():
                    raw_records.append(
                        {
                            "id": p.stem,
                            "audio_filepath": str(p),
                            "text": txt_path.read_text(encoding="utf-8").strip(),
                            "category": "train",
                        }
                    )

    # Fast existence check on large manifests (>5,000 rows): verify first & last row unless verify_files=True
    check_each = verify_files or (len(raw_records) <= 2000)

    samples: list[AudioSample] = []
    for idx, rec in enumerate(raw_records):
        stats["total_found"] += 1
        cat = str(rec.get("category") or "train").strip()
        if allowed_categories is not None and cat not in allowed_categories:
            stats["skipped_category"] += 1
            continue

        text = str(rec.get("text") or rec.get("transcript") or "").strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            stats["skipped_empty_text"] += 1
            continue

        need_check = check_each or idx == 0 or idx == len(raw_records) - 1
        audio_path = _resolve_audio_path(base_dir, rec, check_exists=need_check)
        if audio_path is None:
            stats["skipped_missing"] += 1
            continue

        dur_raw = rec.get("duration")
        try:
            dur = float(dur_raw) if dur_raw not in (None, "") else get_audio_duration(audio_path)
        except Exception:
            dur = get_audio_duration(audio_path)

        if dur < min_duration or dur > max_duration:
            stats["skipped_duration"] += 1
            continue

        samples.append(
            AudioSample(
                id=str(rec.get("id") or f"sample_{idx:05d}"),
                audio_path=audio_path,
                text=text,
                duration=dur,
                category=cat,
            )
        )
        stats["kept"] += 1

    return samples, stats


def split_train_val(
    samples: list[AudioSample], val_ratio: float = 0.05, max_val: int = 1000, seed: int = 42
) -> tuple[list[AudioSample], list[AudioSample]]:
    if len(samples) < 4:
        return samples, samples[:1]
    items = list(samples)
    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, min(max_val, len(items) // 2, int(round(len(items) * val_ratio))))
    return items[n_val:], items[:n_val]


# ---------------------------------------------------------------------------
# Normalization, CER, and Morph-WER (MeCab/UniDic for JAP, Jieba for CHN)
# ---------------------------------------------------------------------------
def normalize_cjk_text(text: str) -> str:
    """NFKC normalize (fullwidth->halfwidth ASCII/digits), strip HTML, lowercase, strip punct & whitespace."""
    t = HTML_TAG_RE.sub("", text or "")
    t = unicodedata.normalize("NFKC", t).lower()
    return PUNCT_SPACE_RE.sub("", t).strip()


_CJK_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2,
    "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CJK_UNITS = {"十": 10, "百": 100, "千": 1000}
_ITN_SKIP_WORDS = {"十分", "千万", "万一", "一一", "两两", "百百", "千千", "十十", "零零"}
_CHN_SINGLE_UNIT_RE = re.compile(
    r"([零〇一二两三四五六七八九十])(?=(?:年|月|日|号|点|分|秒|元|块|万|亿|个|款|名|次|倍|级|代|岁|楼|频道|季度|公里|千瓦|匹|马力|辆|台|颗|项|条|件|人|天|周|小时|分钟|%))"
)
_JAP_SINGLE_UNIT_RE = re.compile(
    r"([零〇一二三四五六七八九十])(?=(?:人|つ|番|回|年|月|日|週間|時間|分|秒|件|個|台|社|名|万|億|兆|円|度|階|位|割|倍|代目|キロ|メートル|センチ|ミリ|グラム|リットル|%))"
)


def _parse_cjk_int_0_9999(s: str) -> str | None:
    """Parse Chinese/Japanese numeral <= 9999 or digit-by-digit year/code into Arabic string."""
    if not s:
        return None
    if s in _ITN_SKIP_WORDS:
        return None
    has_unit = any(ch in _CJK_UNITS for ch in s)
    if not has_unit:
        # Digit-by-digit: only convert safe patterns (contains 零/〇, or 4-digit year 19xx/20xx, or single digit)
        if len(s) == 1 and s in _CJK_DIGITS:
            return str(_CJK_DIGITS[s])
        if ("零" in s or "〇" in s) and all(ch in _CJK_DIGITS and ch not in {"两", "兩"} for ch in s):
            return "".join(str(_CJK_DIGITS[ch]) for ch in s)
        if len(s) == 4 and s[:2] in {"一九", "二零", "二〇"} and all(ch in _CJK_DIGITS for ch in s):
            return "".join(str(_CJK_DIGITS[ch]) for ch in s)
        return None

    # Positional place-value number (e.g. 三十八, 六千两百五十七, 一千零二十, 五十, 十二)
    total = 0
    cur = 0
    seen_units: set[int] = set()
    for i, ch in enumerate(s):
        if ch in _CJK_DIGITS:
            if ch in {"两", "兩"} and (i + 1 >= len(s) or s[i + 1] not in {"百", "千"}):
                return None
            cur = _CJK_DIGITS[ch]
        elif ch in _CJK_UNITS:
            u = _CJK_UNITS[ch]
            if u in seen_units:
                return None
            seen_units.add(u)
            total += (cur if cur != 0 else 1) * u
            cur = 0
        else:
            return None
    total += cur
    return str(total)


def _convert_cjk_num_expr(expr: str) -> str:
    """Convert CJK integer or decimal (e.g. 三十八点六五 -> 38.65, 十四点八 -> 14.8)."""
    if re.fullmatch(r"\d+(?:\.\d+)?", expr):
        return expr
    if "点" in expr:
        parts = expr.split("点", 1)
        left, right = parts[0], parts[1]
        l_val = left if re.fullmatch(r"\d+", left) else _parse_cjk_int_0_9999(left)
        if l_val is None:
            return expr
        if right and all(ch in _CJK_DIGITS and ch not in {"两", "兩"} for ch in right):
            r_val = "".join(str(_CJK_DIGITS[ch]) for ch in right)
            return f"{l_val}.{r_val}"
        return expr
    val = _parse_cjk_int_0_9999(expr)
    return val if val is not None else expr


def normalize_cjk_itn(text: str, lang: str) -> str:
    """
    ITN-normalized canonical text for pure ASR speech accuracy evaluation:
    normalizes spoken numerals, percentages, decimals, thousand-commas, HTML tags,
    and Japanese inline furigana symmetrically on both ref and hyp.
    """
    t = HTML_TAG_RE.sub("", text or "")
    t = unicodedata.normalize("NFKC", t).lower()
    lang_u = lang.upper()
    if lang_u in {"JAP", "JA", "JAPANESE"}:
        t = JAP_FURIGANA_RE.sub("", t)

    # Strip thousand separators inside digits (1,100 -> 1100; 1,000,000 -> 1000000)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)

    # 1. Spoken percentages -> <num>%
    if lang_u in {"JAP", "JA", "JAPANESE"}:
        t = re.sub(
            r"([零〇一二三四五六七八九十百千点\d.]+)\s*(?:パーセント|ぱーせんと)",
            lambda m: _convert_cjk_num_expr(m.group(1)) + "%",
            t,
        )
    else:
        t = re.sub(
            r"百分之([零〇一二两三四五六七八九十百千点\d.]+)",
            lambda m: _convert_cjk_num_expr(m.group(1)) + "%",
            t,
        )

    # 2. Spoken decimals (not time expressions like 四点三十分 / 八点整 / 九点半)
    t = re.sub(
        r"([零〇一二两三四五六七八九十百千]+点[零〇一二三四五六七八九]+)(?![十百千分半整钟時])",
        lambda m: _convert_cjk_num_expr(m.group(1)),
        t,
    )

    # 3. Multi-char CJK numbers (e.g. 二零二六, 三十八, 六千两百五十七, 五十, 十二)
    t = re.sub(
        r"[零〇一二两三四五六七八九十百千]{2,}",
        lambda m: _parse_cjk_int_0_9999(m.group(0)) or m.group(0),
        t,
    )

    # 4. Ordinals 第X and single-digit numerals directly preceding explicit counters/units
    t = re.sub(
        r"第([一二三四五六七八九十])",
        lambda m: "第" + (_parse_cjk_int_0_9999(m.group(1)) or m.group(1)),
        t,
    )
    if lang_u in {"JAP", "JA", "JAPANESE"}:
        t = _JAP_SINGLE_UNIT_RE.sub(lambda m: _parse_cjk_int_0_9999(m.group(1)) or m.group(1), t)
    else:
        def _chn_single_sub(m: re.Match[str]) -> str:
            ch = m.group(1)
            nxt = t[m.end() : m.end() + 2]
            # Keep idiom 十分 (very) unless followed by 钟 (10 minutes) or preceded by 点
            if ch == "十" and nxt.startswith("分") and not nxt.startswith("分钟"):
                prev = t[m.start() - 1 : m.start()] if m.start() > 0 else ""
                if prev != "点":
                    return ch
            return _parse_cjk_int_0_9999(ch) or ch
        t = _CHN_SINGLE_UNIT_RE.sub(_chn_single_sub, t)

    return ITN_PUNCT_SPACE_RE.sub("", t).strip()


def _get_ja_tagger():
    global _JA_TAGGER
    if _JA_TAGGER is None:
        import fugashi
        _JA_TAGGER = fugashi.Tagger()
    return _JA_TAGGER


def _ensure_jieba():
    global _JIEBA_READY
    if not _JIEBA_READY:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            import jieba
            jieba.setLogLevel(logging.WARNING)
            jieba.initialize()
        _JIEBA_READY = True
    import jieba
    return jieba


def tokenize_morphemes(text: str, lang: str, itn: bool = False) -> list[str]:
    """
    Strip punctuation/whitespace first (with optional ITN numeral normalization),
    then split into language-appropriate morphemes/words:
      - JAP / ja: MeCab + UniDic via fugashi
      - CHN / zh: jieba word/morpheme segmentation (keeps alphanumeric/English words intact)
    """
    clean = normalize_cjk_itn(text, lang) if itn else normalize_cjk_text(text)
    if not clean:
        return []
    lang_u = lang.upper()
    if lang_u in {"JAP", "JA", "JAPANESE"}:
        tagger = _get_ja_tagger()
        return [w.surface for w in tagger(clean) if w.surface.strip()]
    else:
        jieba = _ensure_jieba()
        return [tok for tok in jieba.cut(clean, HMM=True) if tok.strip()]


def compute_cer(
    refs: list[str], preds: list[str], normalize: bool = True, lang: str = "CHN", itn: bool = False
) -> float:
    if not refs:
        return 0.0
    if itn:
        r_clean = [normalize_cjk_itn(r, lang) for r in refs]
        p_clean = [normalize_cjk_itn(p, lang) for p in preds]
    elif normalize:
        r_clean = [normalize_cjk_text(r) for r in refs]
        p_clean = [normalize_cjk_text(p) for p in preds]
    else:
        r_clean = [r.strip() for r in refs]
        p_clean = [p.strip() for p in preds]
    pairs = [(r, p) for r, p in zip(r_clean, p_clean) if r]
    if not pairs:
        return 0.0
    return float(jiwer.cer([x[0] for x in pairs], [x[1] for x in pairs]))


def compute_morph_wer(refs: list[str], preds: list[str], lang: str, itn: bool = False) -> float:
    """Compute Morpheme-level WER (immune to whitespace differences in CHN/JAP)."""
    if not refs:
        return 0.0
    ref_strs: list[str] = []
    pred_strs: list[str] = []
    for r, p in zip(refs, preds):
        r_toks = tokenize_morphemes(r, lang, itn=itn)
        if not r_toks:
            continue
        p_toks = tokenize_morphemes(p, lang, itn=itn)
        ref_strs.append(" ".join(r_toks))
        pred_strs.append(" ".join(p_toks))
    if not ref_strs:
        return 0.0
    return float(jiwer.wer(ref_strs, pred_strs))


def compute_metrics(refs: list[str], preds: list[str], lang: str) -> dict[str, float]:
    return {
        "morph_wer": compute_morph_wer(refs, preds, lang, itn=False),
        "cer": compute_cer(refs, preds, normalize=True, lang=lang, itn=False),
        "itn_morph_wer": compute_morph_wer(refs, preds, lang, itn=True),
        "itn_cer": compute_cer(refs, preds, normalize=True, lang=lang, itn=True),
    }


# ---------------------------------------------------------------------------
# Silero VAD (ONNX) chunking for long & super_long audio inference/benchmark
# ---------------------------------------------------------------------------
def _get_vad_model():
    global _VAD_MODEL
    if _VAD_MODEL is None:
        from silero_vad import load_silero_vad
        _VAD_MODEL = load_silero_vad(onnx=True)
    return _VAD_MODEL


def _split_long_span_at_valley(
    audio: np.ndarray, start_s: int, end_s: int, max_samples: int
) -> list[tuple[int, int]]:
    """Hard-split an uninterrupted span > max_samples at the quietest RMS frame near the limit."""
    out: list[tuple[int, int]] = []
    cur = start_s
    win = int(0.05 * TARGET_SR)
    hop = int(0.02 * TARGET_SR)
    while end_s - cur > max_samples:
        lo = cur + int(max_samples * 0.65)
        hi = min(end_s, cur + max_samples)
        best_pos = hi
        best_rms = 1e9
        for pos in range(lo, max(lo + 1, hi - win), hop):
            rms = float(np.sqrt(np.mean(audio[pos : pos + win] ** 2)))
            if rms < best_rms:
                best_rms = rms
                best_pos = pos + win // 2
        out.append((cur, best_pos))
        cur = best_pos
    if end_s - cur > int(0.2 * TARGET_SR):
        out.append((cur, end_s))
    return out


def segment_audio_vad(
    audio_16k: np.ndarray,
    max_chunk_sec: float = 22.0,
    pad_sec: float = 0.15,
) -> list[np.ndarray]:
    return [
        audio_16k[start:end]
        for start, end in segment_audio_vad_spans(audio_16k, max_chunk_sec, pad_sec)
    ]


def segment_audio_vad_spans(
    audio_16k: np.ndarray,
    max_chunk_sec: float = 22.0,
    pad_sec: float = 0.15,
) -> list[tuple[int, int]]:
    """Return Silero VAD chunk boundaries as sample offsets in the input."""
    n = len(audio_16k)
    if n <= int(max_chunk_sec * TARGET_SR):
        return [(0, n)]

    from silero_vad import get_speech_timestamps

    vad_model = _get_vad_model()
    wav_tensor = torch.from_numpy(audio_16k)
    speech_ts = get_speech_timestamps(
        wav_tensor,
        vad_model,
        sampling_rate=TARGET_SR,
        threshold=0.35,
        min_speech_duration_ms=200,
        min_silence_duration_ms=250,
    )
    max_samples = int(max_chunk_sec * TARGET_SR)
    pad_samples = int(pad_sec * TARGET_SR)

    if not speech_ts:
        return _split_long_span_at_valley(audio_16k, 0, n, max_samples)

    # Expand oversized individual VAD spans first
    atomic_spans: list[tuple[int, int]] = []
    for ts in speech_ts:
        s, e = int(ts["start"]), int(ts["end"])
        if e - s > max_samples:
            atomic_spans.extend(_split_long_span_at_valley(audio_16k, s, e, max_samples))
        else:
            atomic_spans.append((s, e))

    # Greedily merge adjacent speech spans up to max_chunk_sec
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = atomic_spans[0]
    for s, e in atomic_spans[1:]:
        if (e - cur_s) <= max_samples and (s - cur_e) <= int(2.5 * TARGET_SR):
            cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    chunks: list[tuple[int, int]] = []
    for s, e in merged:
        ps = max(0, s - pad_samples)
        pe = min(n, e + pad_samples)
        if pe - ps >= int(0.25 * TARGET_SR):
            chunks.append((ps, pe))
    return chunks if chunks else [(0, n)]


def inspect_data_dir_quick(data_dir: Path) -> tuple[int, str]:
    """Quickly count available audio files / manifest entries for interactive menu display."""
    if not data_dir.exists():
        return 0, "chưa tồn tại"
    m_jsonl = data_dir / "manifest.jsonl"
    if m_jsonl.exists():
        n = sum(1 for l in m_jsonl.open("r", encoding="utf-8") if l.strip())
        return n, "manifest.jsonl"
    m_csv = data_dir / "manifest.csv"
    if m_csv.exists():
        with m_csv.open("r", encoding="utf-8-sig", newline="") as f:
            n = sum(1 for _ in csv.DictReader(f))
        return n, "manifest.csv"
    audio_files = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    paired = sum(1 for p in audio_files if p.with_suffix(".txt").exists())
    if paired > 0:
        return paired, f"{paired} cặp audio+.txt"
    if audio_files:
        return len(audio_files), f"{len(audio_files)} audio (chưa có manifest/.txt)"
    return 0, "trống"
