# Japanese ASR

Dự án nhận dạng giọng nói tiếng Nhật sử dụng Kotoba-Whisper-v2.0 và adapter LoRA. Web UI hỗ trợ tải audio, thu âm, nhận dạng và đối chiếu hai model trên cùng bản ghi. Khi có transcript tham chiếu, UI tính Morph-WER và CER, đồng thời đánh dấu lỗi thay sai, bỏ sót và chèn thừa.

## Trạng thái bàn giao

| Thành phần | Phiên bản hoặc vị trí |
| --- | --- |
| Model gốc | `kotoba-tech/kotoba-whisper-v2.0`, revision `7eb575277d18909a4af8a24e3ae8cce2e99794ae` |
| Adapter đã chọn | `best_lora` ở bước 2.500, phát hành trong Release `v0.1.0` |
| Môi trường đã kiểm tra | Ubuntu, Python 3.12, PyTorch 2.11.0 với CUDA 12.8, suy luận BF16 trên GPU NVIDIA |
| Web và CLI | [web_asr.py](web_asr.py) · [benchmark_dev_vad.py](JAP/diagnostics/benchmark_dev_vad.py) |
| Chuẩn bị dữ liệu và huấn luyện | [prepare_customer_pilot.py](JAP/diagnostics/prepare_customer_pilot.py) · [run_jap_train.py](run_jap_train.py) |

Git chứa mã nguồn, cấu hình, test và số liệu tổng hợp. Adapter LoRA tải từ GitHub Release. Train/test audio, transcript, kết quả theo file, log và checkpoint trung gian được bàn giao qua kho dữ liệu riêng của nhóm.

## Khởi chạy từ bản clone mới

Cần Python 3.12, Git và `curl`. Máy chạy nhận dạng cần GPU NVIDIA hỗ trợ BF16 và driver tương thích CUDA 12.8. Trên Ubuntu có thể dùng `nvidia-smi` để kiểm tra driver trước khi chạy model.

```bash
git clone https://github.com/hoanganh1601/japanese-asr.git
cd japanese-asr

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints.txt -r requirements_jap.txt -r requirements_ui.txt
python -m pip check

python scripts/download_jap_model.py
```

Tải adapter từ Release và kiểm tra SHA-256 trước khi giải nén. Gói tự đặt hai file PEFT vào thư mục adapter mặc định của Web UI và CLI.

```bash
artifact_dir="$(mktemp -d)"
release_url=https://github.com/hoanganh1601/japanese-asr/releases/download/v0.1.0
curl -fL --retry 2 -o "$artifact_dir/japanese-asr-lora-v0.1.0.tar.gz" \
  "$release_url/japanese-asr-lora-v0.1.0.tar.gz"
curl -fL --retry 2 -o "$artifact_dir/japanese-asr-lora-v0.1.0.tar.gz.sha256" \
  "$release_url/japanese-asr-lora-v0.1.0.tar.gz.sha256"
(cd "$artifact_dir" && sha256sum -c japanese-asr-lora-v0.1.0.tar.gz.sha256) &&
  tar -xzf "$artifact_dir/japanese-asr-lora-v0.1.0.tar.gz" -C .
```

Kiểm tra rồi mở Web UI.

```bash
python -m unittest discover -s tests
python web_asr.py --check
python -u web_asr.py --host 127.0.0.1 --port 7860
```

Mở `http://127.0.0.1:7860`. Tải audio hoặc thu âm, nhập transcript đã kiểm chứng nếu muốn tính điểm, rồi bấm **Nhận dạng và so sánh**. Trên máy chạy từ xa, chuyển tiếp cổng 7860 qua SSH hoặc VS Code Remote. Luồng upload hoạt động khi chỉ có model và adapter. Kho mẫu tự xuất hiện sau khi đặt bộ test và manifest vào `JAP/test_audio/`.

### Cấu hình suy luận

- Audio được giải mã về mono 16 kHz. Silero VAD chia lời nói thành đoạn tối đa 14 giây trước khi thêm đệm 0,15 giây hai đầu.
- Web UI mặc định dùng beam 3 cho cả Kotoba gốc và LoRA. Bộ kiểm tra cụm lặp chỉ sửa khi bản chép Kotoba gốc xác nhận cụm lặp dư và phần chữ xung quanh khớp.
- Có thể bật hoặc tắt đối chiếu cụm lặp trong **Tùy chọn nâng cao**. Mốc thời gian của các đoạn đã sửa nằm trong **Thông tin kỹ thuật**.

## Kết quả kiểm thử

Hai model được chấm trên cùng 320 file, tổng khoảng 15,43 giờ. Mỗi nhóm độ dài có 80 file. Hai lượt dùng beam 3, đoạn 14 giây và đệm 0,15 giây. Bảng ghi kết quả trước khi bật cơ chế kiểm tra cụm lặp.

| Nhóm | ITN Morph-WER Kotoba gốc | ITN Morph-WER Kotoba + LoRA |
| --- | ---: | ---: |
| Ngắn | 5,64% | 5,32% |
| Trung bình | 6,67% | 6,21% |
| Dài | 8,10% | 6,82% |
| Rất dài | 13,73% | 11,87% |
| **Tổng** | **12,59%** | **10,88%** |

ITN CER tổng giảm từ **11,39% xuống 9,74%**. RTF của Kotoba gốc là **0,0164**, của LoRA là **0,0238**. RTF là thời gian suy luận chia cho thời lượng audio. Các số liệu trên thuộc bộ kiểm thử bàn giao. Cần đánh giá riêng trên bản ghi nghiệp vụ trước khi đặt mục tiêu cho dữ liệu khách hàng. [Số liệu tổng hợp](JAP/benchmarks/beam3_summary.json)

### Chấm bộ dev hoặc kiểm thử

Đặt mỗi bản ghi và transcript UTF-8 cùng tên trong thư mục `audio/` của bộ dev. Ví dụ `meeting_01.wav` và `meeting_01.txt`. Công cụ tạo JSONL với `id`, `audio_relpath`, `text` và `duration_sec`. Để tái lập benchmark 320 file, dùng manifest gốc tại `JAP/test_audio/manifest.jsonl` với cùng tham số.

```bash
python JAP/diagnostics/build_dev_vad_natural.py --dev-dir JAP/dev_vad_customer
python -u JAP/diagnostics/benchmark_dev_vad.py \
  --manifest JAP/dev_vad_customer/manifest.jsonl \
  --chunk-sec 14 --pad-sec 0.15 --num-beams 3 --trace-chunks \
  --output outputs/customer_lora.json
```

Dùng cờ `--base` và tên file output khác để chấm Kotoba gốc. Dùng `--adapter` để đánh giá một checkpoint khác. Thêm `--repair-repetitions` vào lệnh LoRA khi cần chấm cùng cơ chế kiểm tra cụm lặp của UI. Với lượt dài, có thể chạy lệnh benchmark bằng `nohup` và chuyển stdout vào `logs/`.

## Huấn luyện tiếp

Run gốc dùng 51.920 clip train (98,21 giờ) và 1.000 clip validation. Cấu hình gồm một epoch, 3.245 bước cập nhật, batch 4, tích lũy gradient 4, learning rate `5e-5`, LoRA rank 16 và alpha 32. Adapter phát hành được chọn tại bước 2.500 theo Morph-WER validation trên 200 clip.

Để kiểm tra dữ liệu huấn luyện được bàn giao, đặt audio và manifest vào `JAP/train_audio/`, sau đó chạy:

```bash
python run_jap_train.py --dry-run
```

Với dữ liệu mới, đặt cặp audio và TXT theo cấu trúc `JAP/customer_finetune/{train,val}/audio/<source_recording_id>/`. Công cụ dưới đây kiểm tra audio, transcript, trùng dữ liệu và mã ghi âm xuất hiện ở cả hai tập.

```bash
python JAP/diagnostics/prepare_customer_pilot.py
python run_jap_train.py --dry-run \
  --data-dir JAP/customer_finetune/train \
  --manifest JAP/customer_finetune/train/manifest.jsonl \
  --val-manifest JAP/customer_finetune/val/manifest.jsonl
```

Khi bắt đầu pilot, dùng `--resume-lora` trỏ đến thư mục adapter đã bàn giao và chọn một `--output-dir` riêng. So sánh adapter cũ và mới trên cùng bộ dev độc lập bằng ITN Morph-WER, lỗi bỏ sót và RTF. Giữ nhóm audio ngắn trong lượt đánh giá để phát hiện suy giảm.

## Cấu trúc mã nguồn

| Đường dẫn | Nội dung |
| --- | --- |
| `web_asr.py` | Web UI và phiên suy luận |
| `scripts/` | Tải model, xử lý audio, giải mã, chấm điểm và hiển thị lỗi |
| `JAP/model_config.json` | Model gốc, revision và vị trí dữ liệu |
| `JAP/train_jap.py` | Huấn luyện LoRA và lưu checkpoint |
| `JAP/diagnostics/` | Tạo manifest và hỗ trợ đánh giá theo đoạn |
| `JAP/benchmarks/beam3_summary.json` | Kết quả tổng hợp và theo nhóm độ dài |
| `tests/` | Test cho căn chỉnh lỗi, nạp transcript và sửa cụm lặp |
