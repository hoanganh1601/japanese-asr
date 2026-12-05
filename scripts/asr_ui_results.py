"""Safe, aligned error displays using the same Japanese normalization as scoring."""
from __future__ import annotations

from html import escape

import jiwer
from asr_data_utils import normalize_cjk_itn, normalize_cjk_text, tokenize_morphemes

RESULT_CSS = """
:host { color:#142744; font-family:Inter,Arial,'Noto Sans JP',sans-serif; container-type:inline-size; }
* { box-sizing:border-box; }
.waiting {padding:16px;color:#485f7a;font-size:13px;line-height:1.6;}
.summary {display:flex;align-items:center;justify-content:space-between;gap:12px;padding:13px 16px;border:1px solid #d9e4f7;border-radius:12px;background:#eef4ff;margin-bottom:12px;flex-wrap:wrap;}
.summary strong {color:#1b3670;font-size:15px;}
.summary.better {background:#edf8f3;border-color:#c8e9d8;}
.summary.better strong {color:#1b6146;}
.summary.worse {background:#fff5ed;border-color:#f5d6c3;}
.summary.worse strong {color:#843c1c;}
.muted {color:#485f7a;font-size:12px;line-height:1.65;}
.models {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;}
.models.single {grid-template-columns:1fr;}
.card {border:1px solid #d7e1ee;background:#fff;color:#142744;border-radius:14px;overflow:hidden;min-width:0;}
.card.lora {border-color:#b8caf7;}
.card-head {padding:14px 16px;border-bottom:1px solid #e7edf2;display:flex;justify-content:space-between;align-items:center;gap:8px;background:#f7f9fc;}
.lora .card-head {background:#eef4ff;}
.card-head h2 {margin:0;font-size:18px;letter-spacing:-.4px;color:#142744!important;}
.tag {background:#e1ebff;color:#214694;border-radius:20px;padding:5px 8px;font-size:11px;white-space:nowrap;}
.base .tag {background:#edf1f6;color:#52667d;}
.metrics {padding:14px 16px 12px;display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.metric {background:#f5f8fc;border-radius:8px;padding:9px 10px;min-width:0;}
.metric label {font-size:10px;text-transform:uppercase;letter-spacing:.35px;color:#485f7a;display:block;}
.metric b {font-size:26px;letter-spacing:-.8px;display:block;color:#17346b;line-height:1.3;font-variant-numeric:tabular-nums;}
.metric.small b {font-size:17px;letter-spacing:0;}
.counts {padding:0 16px 12px;display:flex;gap:5px;flex-wrap:wrap;}
.count {border-radius:6px;background:#f3f6f9;color:#40596d;font-size:12px;padding:5px 8px;}
.count.bad {background:#fff0ee;color:#a62d31;}
.align {border-top:1px solid #e7edf2;padding:13px 16px 16px;}
.align-label {color:#485f7a;font-size:11px;font-weight:700;letter-spacing:.45px;text-transform:uppercase;margin:0 0 5px;}
.jp {color:#142744!important;font-family:'Noto Sans JP','Yu Gothic','Meiryo',sans-serif;font-size:15px;line-height:1.9;overflow-wrap:anywhere;max-height:220px;overflow:auto;background:#f6f8fc;border-radius:8px;padding:8px 10px;}
.jp + .align-label {margin-top:10px;}
.tok {color:#172b3a;padding:2px 1px;border-radius:3px;}
.sub {background:#ffe1e1;color:#9d1c28;border-bottom:2px solid #dc4857;}
.del {background:#fff0d2;color:#8b4700;border-bottom:2px dashed #bd7400;}
.ins {background:#f0e6ff;color:#6936a1;border-bottom:2px solid #9760c4;}
.gap {font-size:12px;font-style:italic;}
.legend {display:flex;gap:8px;flex-wrap:wrap;font-size:11px;padding:0 0 12px;color:#415f72;}
.legend span {padding:3px 7px;border-radius:4px;}
.table-wrap {max-height:260px;overflow:auto;margin-top:16px;border-top:1px solid #e2eaf0;}
table {width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed;}
th {text-align:left;color:#5b7080;font-size:11px;background:#f5f8fa;position:sticky;top:0;}
th,td {padding:9px 8px;border-bottom:1px solid #edf2f5;word-break:break-word;}
th:first-child {width:24%;}
.success {background:#edf8f3;border-radius:8px;padding:12px 14px;color:#23654d;font-size:13px;margin-top:14px;}
.note {margin-top:10px;font-size:12px;color:#485f7a;line-height:1.55;}
@media(max-width:660px){.models{grid-template-columns:1fr;}}
"""

EMPTY = (
    '<div class="summary"><strong>Bấm Nhận dạng và so sánh để chạy hai model.</strong></div>'
    '<div class="models">'
    '<section class="card base"><div class="card-head"><h2>Kotoba gốc</h2></div>'
    '<div class="waiting">Kết quả từ model ban đầu.</div></section>'
    '<section class="card lora"><div class="card-head"><h2>Kotoba + LoRA</h2></div>'
    '<div class="waiting">Kết quả từ model được tinh chỉnh cho dự án.</div></section></div>'
)


def aligned_errors(reference: str, prediction: str, mode: str):
    if mode == "ITN CER":
        refs = list(normalize_cjk_itn(reference, "JAP"))
        preds = list(normalize_cjk_itn(prediction, "JAP"))
    else:
        itn = mode == "ITN Morph-WER"
        refs = tokenize_morphemes(reference, "JAP", itn=itn)
        preds = tokenize_morphemes(prediction, "JAP", itn=itn)
    if not refs:
        return None
    alignment = jiwer.process_words(" ".join(refs), " ".join(preds))
    ref_html, pred_html, errors = [], [], []
    names = {"substitute": ("sub", "Thay sai"), "delete": ("del", "Thiếu"), "insert": ("ins", "Thừa")}
    for chunk in alignment.alignments[0]:
        r = refs[chunk.ref_start_idx:chunk.ref_end_idx]
        p = preds[chunk.hyp_start_idx:chunk.hyp_end_idx]
        if chunk.type == "equal":
            ref_html.extend(f'<span class="tok">{escape(t)}</span>' for t in r)
            pred_html.extend(f'<span class="tok">{escape(t)}</span>' for t in p)
            continue
        cls, name = names[chunk.type]
        rtext, ptext = "".join(r), "".join(p)
        title = escape(f"{name}: {rtext or '∅'} → {ptext or '∅'}", quote=True)
        ref_html.append(f'<span class="tok {cls}" title="{title}">{escape(rtext) if r else "<span class=gap>∅</span>"}</span>')
        pred_html.append(f'<span class="tok {cls}" title="{title}">{escape(ptext) if p else "<span class=gap>[thiếu]</span>"}</span>')
        errors.append({"kind": name, "class": cls, "ref": rtext, "pred": ptext})
    return {"reference_html": "".join(ref_html), "prediction_html": "".join(pred_html),
            "errors": errors, "substitutions": alignment.substitutions,
            "deletions": alignment.deletions, "insertions": alignment.insertions,
            "reference_count": len(refs), "error_pct": alignment.wer * 100}


def render_results(record, mode="ITN Morph-WER"):
    if not record:
        return EMPTY
    reference = record["reference"]
    details = record["details"]
    model_names = ["base", "lora"] if "base" in details else ["lora"]
    key = {"ITN Morph-WER": "itn_morph_wer", "Morph-WER": "morph_wer", "ITN CER": "itn_cer"}[mode]
    cards = []
    scores = {}
    for model_name in model_names:
        pred = record[f"{model_name}_text"]
        data = details[model_name]
        aligned = aligned_errors(reference, pred, mode) if reference else None
        metrics = data.get("metrics_pct", {})
        score = metrics.get(key)
        if score is not None:
            scores[model_name] = score
        primary = f"{score:.2f}%" if score is not None else "—"
        secondary_key = "itn_morph_wer" if mode == "ITN CER" else "itn_cer"
        secondary_label = "ITN Morph-WER" if mode == "ITN CER" else "ITN CER"
        secondary_value = metrics.get(secondary_key)
        secondary = f"{secondary_value:.2f}%" if secondary_value is not None else "—"
        heading = "Kotoba gốc" if model_name == "base" else "Kotoba + LoRA"
        beams = details[f"{model_name}_num_beams"]
        repaired_count = len(data.get("repaired_chunks", []))
        tag = f"Beam {beams}"
        if repaired_count:
            tag += f" · Sửa lặp ở {repaired_count} đoạn"
        card = f'<section class="card {model_name}"><div class="card-head"><h2>{heading}</h2><span class="tag">{escape(tag)}</span></div>'
        card += f'<div class="metrics"><div class="metric"><label>{escape(mode)}</label><b>{primary}</b></div>'
        card += f'<div class="metric"><label>{secondary_label}</label><b>{secondary}</b></div>'
        card += f'<div class="metric small"><label>Suy luận</label><b>{data["infer_sec"]:.3f} s</b></div><div class="metric small"><label>RTF</label><b>{data["rtf"]:.4f}</b></div></div>'
        if aligned:
            card += '<div class="counts">' + "".join(
                f'<span class="count {"bad" if aligned[k] and k != "reference_count" else ""}">{label}: {aligned[k]}</span>'
                for label, k in [("Thay sai S", "substitutions"), ("Thiếu D", "deletions"), ("Thừa I", "insertions"), ("Tham chiếu N", "reference_count")]
            ) + '</div><div class="align">'
            card += f'<div class="align-label">Tham chiếu đã chuẩn hóa</div><div class="jp" lang="ja">{aligned["reference_html"]}</div>'
            card += f'<div class="align-label">Bản chép nhận dạng</div><div class="jp" lang="ja">{aligned["prediction_html"]}</div>'
            if aligned["errors"]:
                card += '<div class="table-wrap"><table><thead><tr><th>Loại lỗi</th><th>Cần nhận dạng</th><th>Model trả về</th></tr></thead><tbody>'
                for err in aligned["errors"]:
                    card += f'<tr><td><span class="{err["class"]}">{err["kind"]}</span></td><td>{escape(err["ref"]) or "∅"}</td><td>{escape(err["pred"]) or "∅"}</td></tr>'
                card += '</tbody></table></div>'
            else:
                card += '<div class="success">Khớp hoàn toàn với tham chiếu sau chuẩn hóa.</div>'
            card += '</div>'
        else:
            card += f'<div class="align"><div class="jp">{escape(pred)}</div><div class="note">Nhập transcript đúng để tính lỗi và xem đối chiếu.</div></div>'
        cards.append(card + '</section>')
    duration = details["audio_sec"]
    headline, tone = "Đã hoàn tất nhận dạng", ""
    if len(scores) == 2:
        delta = scores["base"] - scores["lora"]
        if abs(delta) < 0.0005:
            headline = f"Hai model cùng đạt {scores['lora']:.2f}% {mode}"
        else:
            tone = "better" if delta > 0 else "worse"
            headline = f"LoRA {'giảm' if delta > 0 else 'tăng'} {abs(delta):.2f} điểm phần trăm {mode}"
    html = f'<div class="summary {tone}" role="status"><strong>{escape(headline)}</strong><span class="muted">File hiện tại · {duration:.2f} giây</span></div>'
    if reference:
        html += '<div class="legend"><span class="sub">Thay sai</span><span class="del">Thiếu so với tham chiếu</span><span class="ins">Thừa so với tham chiếu</span></div>'
    html += f'<div class="models {"single" if len(cards)==1 else ""}">' + "".join(cards) + '</div>'
    html += '<div class="note">Morph-WER đo lỗi theo đơn vị từ tiếng Nhật. CER đo lỗi theo ký tự. ITN chuẩn hóa thêm cách viết số. Chỉ số lỗi thấp hơn là tốt hơn.</div>'
    return html
