"""Local Japanese ASR web UI. Model weights are loaded on the first request."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

UI_CSS = """
.gradio-container {width:100%!important;max-width:1820px!important;margin-inline:auto!important;padding:0 clamp(12px,2vw,32px) 36px!important;}
.gradio-container > .main {padding:14px 0 0!important;}
.gradio-container main.contain {padding-inline:0!important;margin-inline:0!important;}
#studio-header {margin:0;}
#studio-bar {min-height:54px;display:flex;align-items:center;justify-content:space-between;gap:12px;border-bottom:1px solid #dbe4ee;color:#10233d;}
#studio-brand {display:flex;align-items:center;gap:10px;font-size:16px;font-weight:750;letter-spacing:-.02em;}
#studio-mark {display:grid;place-items:center;width:30px;height:30px;border-radius:9px;background:#1947d5;color:#fff;font-size:17px;}
#studio-language {font-size:12px;font-weight:650;color:#435774;}
#studio-hero {display:grid;grid-template-columns:minmax(0,1fr) minmax(270px,390px);align-items:center;gap:26px;background:#122a52;border-radius:18px;padding:18px 24px;margin:10px 0 0;color:#fff;}
#studio-hero.solo {grid-template-columns:1fr;}
#studio-hero h1 {color:#fff!important;font-size:clamp(25px,3vw,38px);line-height:1.13;letter-spacing:-.038em;margin:0 0 8px;font-weight:750;}
#studio-hero p {color:#d6e2f7;margin:0;font-size:15px;line-height:1.65;max-width:52ch;}
#studio-hero .benchmark {border:1px solid #ffffff35;background:#ffffff0b;border-radius:12px;padding:12px 16px;}
#studio-hero .benchmark h2 {font-size:12px;color:#d6e2f7!important;letter-spacing:.04em;margin:0;}
#studio-hero .benchmark-values {display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:5px 0;}
#studio-hero .benchmark-values b {font-size:clamp(22px,2.5vw,29px);color:#fff;letter-spacing:-.04em;}
#studio-hero .benchmark-values b:last-child {color:#a8f5df;}
#studio-hero .benchmark-values span {color:#9fbde8;}
#studio-hero .benchmark p {font-size:12px;}
#studio-workspace {gap:20px;}
.studio-panel {background:#fff;border:1px solid #dce5ef;border-radius:18px;padding:20px;min-width:0;}
.studio-panel h2 {font-size:21px;line-height:1.2;letter-spacing:-.035em;margin:2px 0;color:#142744!important;}
#input-panel {flex-grow:0!important;flex-basis:clamp(310px,24vw,390px)!important;}
#result-panel {flex:1 1 540px!important;}
#demo-sample {min-height:34px;color:#1947b5;background:#edf3ff;border-color:#d8e5ff;}
#recognize-btn {min-height:45px;font-weight:700;}
#reference-status p {color:#485f7a;font-size:12px;margin:0;}
#settings-panel,#score-mode,#raw-panel,#technical-panel {border-radius:10px;}
#score-mode {padding:6px 0 0;}
footer {display:none!important;}
@media(max-width:960px){#input-panel,#result-panel{flex:1 1 100%!important;}#studio-hero{gap:18px;}}
@media(max-width:660px){#studio-hero{grid-template-columns:1fr;padding:20px;}.studio-panel{padding:14px;}}
"""

DEFAULT_ADAPTER = ROOT / "JAP/checkpoints/kotoba_whisper_lora_20261202_121448/best_lora"


def studio_theme(gr):
    colors = {
        "body_background_fill": "#f2f5fa", "body_text_color": "#142744",
        "body_text_color_subdued": "#485f7a", "background_fill_primary": "#ffffff",
        "background_fill_secondary": "#f4f7fb", "border_color_primary": "#d7e1ee",
        "block_background_fill": "#ffffff", "block_border_color": "#d7e1ee",
        "block_title_text_color": "#142744", "block_info_text_color": "#485f7a",
        "block_label_background_fill": "#edf3ff", "block_label_text_color": "#223f74",
        "input_background_fill": "#f5f8fc", "input_background_fill_hover": "#edf3ff",
        "input_background_fill_focus": "#ffffff", "input_placeholder_color": "#526881",
        "input_border_color": "#d7e1ee", "input_border_color_focus": "#2859df",
        "button_primary_background_fill": "#1947d5", "button_primary_background_fill_hover": "#163bb1",
        "button_primary_text_color": "#ffffff", "button_primary_text_color_hover": "#ffffff",
        "button_secondary_background_fill": "#f4f7fb", "button_secondary_background_fill_hover": "#e6eefb",
        "button_secondary_text_color": "#263f65", "button_secondary_text_color_hover": "#142744",
        "checkbox_label_background_fill_selected": "#e4edff",
        "checkbox_label_text_color_selected": "#173b97",
        "checkbox_background_color_selected": "#1947d5",
    }
    dark_colors = {f"{key}_dark": value for key, value in colors.items()}
    return gr.themes.Soft(primary_hue="blue", neutral_hue="slate", font=["Inter", "Arial", "sans-serif"]).set(
        **colors, **dark_colors,
    )


def benchmark_card(session):
    if session.adapter.resolve() != DEFAULT_ADAPTER.resolve():
        return ""
    path = ROOT / "JAP/benchmarks/beam3_summary.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["inference"]["num_beams"] != 3:
            return ""
        before, after = report["base"]["overall"], report["lora"]["overall"]
        count = int(after["files"])
        old_rate, new_rate = [float(data["itn_morph_wer_pct"]) for data in (before, after)]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if not count or before["files"] != count:
        return ""
    return (
        '<aside class="benchmark"><h2>ITN Morph-WER trên bộ kiểm thử</h2>'
        f'<div class="benchmark-values"><b>{old_rate:.2f}%</b><span aria-label="xuống">→</span><b>{new_rate:.2f}%</b></div>'
        f'<p>Kotoba gốc → LoRA · {count} file · Beam 3</p></aside>'
    )


class AsrSession:
    def __init__(self, model_dir: Path, adapter: Path):
        self.model_dir = model_dir
        self.adapter = adapter
        self.model = None
        self.processor = None
        self.lock = Lock()

    def load(self):
        if self.model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA không khả dụng; kiểm tra môi trường PyTorch.")
        if not (self.adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Không tìm thấy LoRA: {self.adapter}")
        processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        base = WhisperForConditionalGeneration.from_pretrained(
            self.model_dir, dtype=torch.bfloat16, local_files_only=True
        )
        base.generation_config.max_length = None
        base.generation_config.num_beams = 1
        model = PeftModel.from_pretrained(base, str(self.adapter)).to("cuda").eval()
        self.processor = processor
        self.model = model

    def recognize(self, filepath, reference, compare_base, beams, check_repetitions=True):
        import numpy as np
        import torch
        from asr_data_utils import (
            TARGET_SR, compute_metrics, load_audio_16k_mono, normalize_cjk_text, segment_audio_vad_spans,
        )
        from benchmark_asr import _decode_jap_chunks, _repair_jap_chunk_repetitions

        if not filepath:
            raise ValueError("Hãy tải audio lên hoặc thu âm trước.")
        audio = load_audio_16k_mono(Path(filepath))
        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("Audio rỗng hoặc có giá trị không hợp lệ.")
        duration = len(audio) / TARGET_SR
        if duration > 1800:
            raise ValueError("Giới hạn mỗi lần kiểm tra là 30 phút audio.")
        reference = (reference or "").strip()
        if reference and not normalize_cjk_text(reference):
            raise ValueError("Transcript tham chiếu cần có chữ hoặc số, không chỉ dấu câu.")
        beams = int(beams)
        if beams not in (1, 3):
            raise ValueError("Beam search phải là 1 hoặc 3.")
        details = {"audio_sec": round(duration, 3), "adapter": str(self.adapter),
                   "lora_num_beams": beams, "base_num_beams": beams if compare_base else None,
                   "chunk_sec": 14, "pad_sec": 0.15,
                   "metrics_note": "Chỉ số của file hiện tại; không đại diện WER của toàn bộ dữ liệu."}
        with self.lock:
            self.load()
            start = perf_counter()
            spans = segment_audio_vad_spans(audio, max_chunk_sec=14, pad_sec=0.15)
            chunks = [audio[start_sample:end_sample] for start_sample, end_sample in spans]
            vad_sec = perf_counter() - start
            predictions = {}
            base_chunks = None
            if compare_base:
                with self.model.disable_adapter():
                    torch.cuda.synchronize()
                    start = perf_counter()
                    base_chunks = _decode_jap_chunks(self.model, self.processor, chunks, num_beams=beams)
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - start + vad_sec
                predictions["base"] = "".join(base_chunks)
                details["base"] = {"infer_sec": round(elapsed, 3), "rtf": round(elapsed / duration, 4)}

            torch.cuda.synchronize()
            start = perf_counter()
            lora_chunks = _decode_jap_chunks(self.model, self.processor, chunks, num_beams=beams)
            repaired = []
            if check_repetitions:
                repaired = _repair_jap_chunk_repetitions(
                    self.model, self.processor, chunks, lora_chunks, num_beams=beams, base_texts=base_chunks
                )
            torch.cuda.synchronize()
            elapsed = perf_counter() - start + vad_sec
            predictions["lora"] = "".join(lora_chunks)
            details["lora"] = {
                "infer_sec": round(elapsed, 3), "rtf": round(elapsed / duration, 4),
                "repetition_check_enabled": bool(check_repetitions),
                "reused_base_decode": bool(check_repetitions and compare_base),
                "repaired_chunks": [
                    {"index": i + 1, "start_sec": round(spans[i][0] / TARGET_SR, 3),
                     "end_sec": round(spans[i][1] / TARGET_SR, 3)}
                    for i in repaired
                ],
            }
        if reference:
            for name, pred in predictions.items():
                details[name]["metrics_pct"] = {
                    key: round(value * 100, 3)
                    for key, value in compute_metrics([reference], [pred], "JAP").items()
                }
        if not reference:
            details["metrics_note"] = "Chưa có transcript tham chiếu: không thể tính WER/CER."
        return predictions["lora"], predictions.get("base", ""), details


def build_ui(session):
    import gradio as gr
    from asr_ui_results import EMPTY, RESULT_CSS, render_results
    from audio_references import ReferenceLibrary

    library = ReferenceLibrary()
    demo_id = "jap_short_03"
    demo_row = library.get(demo_id)

    def load_sample(sample_id):
        row = library.get(sample_id)
        if not row:
            raise gr.Error("Không tìm thấy audio mẫu trong manifest.")
        return (row["path"], row["text"],
                f"Tham chiếu từ bộ kiểm thử · **{row['id']}**",
                None, EMPTY, "", "", None)

    def autofill_upload(filepath):
        row = library.match_upload(filepath)
        if row:
            ref = row["text"]
            status = f"Đã xác nhận nội dung file và nạp tham chiếu: **{row['id']}**."
        else:
            ref = ""
            status = "Audio chưa có tham chiếu trong kho. Nhập bản chép đã kiểm chứng để đo WER; có thể để trống để chỉ nhận dạng."
        return ref, status, None, EMPTY, "", "", None

    def clear_audio():
        return "", "Chưa chọn audio.", None, EMPTY, "", "", None

    def load_demo():
        return demo_id, *load_sample(demo_id)

    def recognize(filepath, reference, compare, beams, check_repetitions, mode):
        try:
            lora_text, base_text, details = session.recognize(filepath, reference, compare, beams, check_repetitions)
            record = {"lora_text": lora_text, "base_text": base_text,
                      "reference": (reference or "").strip(), "details": details}
            return lora_text, base_text, details, record, render_results(record, mode)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            raise gr.Error(str(exc)) from exc

    def rescore(record, reference, mode):
        from asr_data_utils import compute_metrics, normalize_cjk_text
        if not record:
            raise gr.Error("Hãy nhận dạng audio trước khi chấm lại.")
        reference = (reference or "").strip()
        if reference and not normalize_cjk_text(reference):
            raise gr.Error("Tham chiếu cần có chữ hoặc số.")
        # Copy state so sessions never alter each other's results.
        record = json.loads(json.dumps(record))
        record["reference"] = reference
        for name in ("base", "lora"):
            if name not in record["details"]:
                continue
            data = record["details"][name]
            data.pop("metrics_pct", None)
            if reference:
                data["metrics_pct"] = {key: round(value*100, 3) for key, value in compute_metrics(
                    [reference], [record[f"{name}_text"]], "JAP").items()}
        record["details"]["metrics_note"] = ("Chỉ số của file hiện tại; không đại diện WER toàn bộ dữ liệu."
                                                 if reference else "Chưa có tham chiếu: không thể tính WER/CER.")
        return record, record["details"], render_results(record, mode)

    with gr.Blocks(title="Japanese ASR Studio", analytics_enabled=False) as app:
        state = gr.State(None)
        benchmark = benchmark_card(session)
        gr.HTML(
            '<div id="studio-bar"><div id="studio-brand"><span id="studio-mark" aria-hidden="true">声</span>'
            'Japanese ASR Studio</div><span id="studio-language">Tiếng Nhật · 日本語</span></div>'
            f'<header id="studio-hero" class="{"" if benchmark else "solo"}"><div>'
            '<h1>Nhận dạng giọng nói tiếng Nhật</h1>'
            '<p>Chuyển audio thành văn bản và đối chiếu độ chính xác của Kotoba gốc và bản tinh chỉnh LoRA.</p>'
            f'</div>{benchmark}</header>',
            elem_id="studio-header", css_template=UI_CSS, apply_default_css=False,
        )
        with gr.Row(equal_height=False, elem_id="studio-workspace"):
            with gr.Column(min_width=0, elem_id="input-panel", elem_classes="studio-panel"):
                gr.Markdown("## Audio và tham chiếu")
                samples = gr.Dropdown(choices=library.choices(), value=demo_id if demo_row else None,
                                      label=f"Kho audio có transcript · {len(library.rows)} mẫu")
                audio = gr.Audio(value=demo_row["path"] if demo_row else None,
                                 sources=["upload", "microphone"], type="filepath",
                                 label="Audio kiểm tra", buttons=["download"])
                run = gr.Button("Nhận dạng và so sánh", variant="primary", elem_id="recognize-btn")
                reference = gr.Textbox(value=demo_row["text"] if demo_row else "",
                                       label="Transcript tham chiếu", lines=3,
                                       placeholder="Có thể để trống nếu chỉ cần nhận dạng.")
                reference_status = gr.Markdown(
                    "Báo cáo doanh thu · Mẫu từ bộ kiểm thử" if demo_row else "Chọn audio để bắt đầu.",
                    elem_id="reference-status",
                )
                with gr.Accordion("Tùy chọn nâng cao", open=False, elem_id="settings-panel"):
                    compare = gr.Checkbox(value=True, label="So sánh với Kotoba gốc")
                    beams = gr.Dropdown(choices=[1, 3], value=3, label="Beam search cho cả hai model")
                    check_repetitions = gr.Checkbox(value=True, label="Kiểm tra cụm lặp với Kotoba gốc")
                    rescore_btn = gr.Button("Chấm lại với transcript đã sửa", variant="secondary")
                    demo = gr.Button("Quay về mẫu báo cáo doanh thu", elem_id="demo-sample",
                                     visible=demo_row is not None)
            with gr.Column(min_width=0, elem_id="result-panel", elem_classes="studio-panel"):
                gr.Markdown("## Kết quả nhận dạng")
                mode = gr.Radio(choices=["ITN Morph-WER", "Morph-WER", "ITN CER"], value="ITN Morph-WER",
                                label="Chỉ số dùng để đối chiếu", elem_id="score-mode")
                results = gr.HTML(EMPTY, css_template=RESULT_CSS, apply_default_css=False)
                with gr.Accordion("Bản chép nguyên văn", open=False, elem_id="raw-panel"):
                    with gr.Row():
                        base_text = gr.Textbox(label="Kotoba gốc", lines=6, interactive=False)
                        lora_text = gr.Textbox(label="Kotoba + LoRA", lines=6, interactive=False)
                with gr.Accordion("Thông tin kỹ thuật", open=False, elem_id="technical-panel"):
                    details = gr.JSON(label="Kết quả của lượt nhận dạng")
        run.click(recognize, inputs=[audio, reference, compare, beams, check_repetitions, mode],
                  outputs=[lora_text, base_text, details, state, results], concurrency_limit=1)
        mode.change(render_results, inputs=[state, mode], outputs=results, concurrency_limit=1)
        rescore_btn.click(rescore, inputs=[state, reference, mode], outputs=[state, details, results], concurrency_limit=1)
        reset_outputs = [reference, reference_status, state, results, base_text, lora_text, details]
        samples.input(load_sample, inputs=samples, outputs=[audio] + reset_outputs, concurrency_limit=1)
        demo.click(load_demo, outputs=[samples, audio] + reset_outputs, concurrency_limit=1)
        audio.upload(lambda filepath: (None, *autofill_upload(filepath)),
                     inputs=audio, outputs=[samples] + reset_outputs, concurrency_limit=1)
        audio.stop_recording(lambda filepath: (None, *autofill_upload(filepath)),
                             inputs=audio, outputs=[samples] + reset_outputs, concurrency_limit=1)
        audio.clear(lambda: (None, *clear_audio()), outputs=[samples] + reset_outputs, concurrency_limit=1)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "JAP/models/kotoba-whisper-v2.0")
    parser.add_argument("--adapter", type=Path,
                        default=DEFAULT_ADAPTER)
    parser.add_argument("--check", action="store_true", help="Build UI and check paths without starting a server or loading GPU weights")
    args = parser.parse_args()
    for path in (args.model_dir / "config.json", args.model_dir / "model.safetensors",
                 args.adapter / "adapter_config.json", args.adapter / "adapter_model.safetensors"):
        if not path.is_file():
            parser.error(f"Missing: {path}")
    app = build_ui(AsrSession(args.model_dir.resolve(), args.adapter.resolve()))
    if args.check:
        print("UI and model paths: OK; GPU weights not loaded")
        return
    app.queue(default_concurrency_limit=1, max_size=8).launch(
        server_name=args.host, server_port=args.port, share=False,
        max_file_size="100mb", show_error=True,
        theme=studio_theme(__import__("gradio")),
        css=UI_CSS,
    )


if __name__ == "__main__":
    main()
