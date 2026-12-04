# Hướng tiếng Việt: triển khai V0–V2 trên ViSEC

*Cập nhật 04/12/2026. Đề xuất gốc: [../huong_tieng_viet.md](../huong_tieng_viet.md).*

## ▶ Trạng thái (04/12/2026 12:30)

**Kết quả: [KET_QUA_V1_V2_2026-12-04.md](KET_QUA_V1_V2_2026-12-04.md).**
- G2 được ủng hộ mạnh: làm phẳng F0 làm ASR nhầm thanh có hệ thống, đa số bị đổi thành thanh ngang.
- G1 không đạt quy tắc khoá trước.

| Bước | Trạng thái | Ghi chú |
|---|---|---|
| V0. Kiểm ViSEC, trích F0 | `EXECUTED` | Mục 2 bên dưới |
| V1a/V2. PhoWhisper-medium, âm thanh gốc và F0 làm phẳng | `EXECUTED` (Kaggle lần 4, bản sửa 4): 5.280/5.280 câu ok cho cả 2 điều kiện, 0 lỗi, batch 1 (đỉnh 3,93 GiB/câu) | Lần 1–3 hỏng do lỗi code; xem 1b–1d |
| V1b. Thanh × F0 × cảm xúc | `EXECUTED` | R² của khuôn thanh 0,108; (b) không đạt quy tắc G1; (c) ≈ (a) |
| V2. Lời gốc so với lời sau làm phẳng | `EXECUTED` | SylER 38,3%; tỉ lệ chỉ đổi thanh 14,8% (đối chứng 0,13%); 62,8% bị đổi thành thanh ngang |
| Đối chứng PSOLA giữ F0 (`resyn`) và đối chứng tiếng Anh | `PENDING` (Kaggle) | Cần để tách méo do tái tổng hợp |
| MFA kiểm ranh giới âm tiết | `PENDING` | |
| SER dưới các phép suy giảm (emotion2vec) | `PENDING` | |
| V3. Tập mâu thuẫn giọng–lời | `PENDING` | |

**Vị trí file:**

| Loại | Đường dẫn | Ghi chú |
|---|---|---|
| Dữ liệu và đầu ra | `D:\MINHTRIHOCCODE\LABB\workspace\lab cô quý\đề tài 2\ViSEC_VN\` | `data_raw/visec_hf_mirror.parquet`, 367 MB, sha256 `6300d01d…b223`; `outputs/v0_*` |
| Code và tài liệu | thư mục này, trong worktree `sharp-bouman-dcd791` | **Chưa commit** |

## 1. Việc Trí cần làm tiếp

1. Mở Kaggle, chọn **New Notebook** rồi **Import** file `kaggle/v1a_visec_phowhisper_kaggle.ipynb`.
2. Chọn Accelerator là **GPU T4 x2** và **bật Internet**.
3. Chọn **Run All**.
   - Cell 3 kiểm sha256 của dữ liệu. Nếu sai, dừng lại.
   - Cell 5 chạy thử 8 câu. Đọc lướt xem lời có hợp lý không.
   - Cell 6 chạy song song: GPU0 xử lý âm thanh gốc, GPU1 xử lý âm thanh đã làm phẳng.
   - Một tài khoản là đủ, không cần chia hai.
4. Tải `visec_asr_outputs.zip` về và giải nén. Chép `out/asr_orig.jsonl` và `out/asr_flat.jsonl` vào `ViSEC_VN/outputs/`.
5. Báo lại để Claude chạy phân tích trên CPU (khoảng 10 phút):
   ```
   python -X utf8 -E -P v1b_tone_f0_analysis.py "<...>/ViSEC_VN/outputs" "<...>/ViSEC_VN/outputs/asr_orig.jsonl"
   ```
   Sau đó Claude viết thêm phần chấm V2: WER giữa lời của bản gốc và bản làm phẳng.

### 1b. Lần chạy Kaggle 1 (04/12/2026 00:30): hỏng, không dùng được

Zip `visec_asr_outputs.zip` đã giải nén vào `ViSEC_VN/kaggle_unzip_20261204/` để lưu vết. **Không chép sang `outputs/`.**

**Hiện tượng:**
- `asr_orig.jsonl` và `asr_flat.jsonl` mỗi file đủ 5.280 dòng, nhưng **`ok` = 0 và `words` trống ở cả 5.280 câu**.
- `smoke.jsonl` (8 câu) và `flat_samples.jsonl` (30 câu) cũng hỏng hết.

**Nguyên nhân** (lỗi code của Claude, không phải lỗi thao tác):
1. Batch 24 câu kèm mốc thời gian theo từ làm CUDA OOM ở cả 220 batch ("Tried to allocate 1.61 GiB", T4 14,56 GiB). Mốc theo từ buộc mô hình giữ lại cross-attention của mọi lớp, nên bộ nhớ tăng theo batch × số token.
2. Khi rơi về chạy từng câu, pipeline của transformers đã **sửa dict đầu vào tại chỗ** (pop mất khoá `raw`). Vì vậy mọi câu đều gặp `ValueError: … dict needs to contain a "raw" key`.
3. Script vẫn ghi các dòng lỗi vào file kết quả, và notebook không kiểm số câu `ok`. Do đó lỗi đi tới tận bước zip mà không ai thấy.

**Đã sửa:**
- Tạo dict mới cho mỗi lần gọi.
- Batch tối đa 8 câu và 40 giây âm thanh. Gặp OOM thì xoá cache rồi chia đôi batch, đệ quy tới khi còn 1 câu.
- Câu lỗi ghi riêng vào `*.errors.jsonl` và không ghi vào file kết quả, nên lần chạy lại tự làm tiếp đúng các câu lỗi.
- Dừng sớm nếu 3 batch đầu hỏng hết. Mã thoát khác 0 nếu còn câu lỗi.
- Notebook `assert` ở bước chạy thử và ở cell cuối. Chỉ tải zip về khi thấy `ALL OK`.
- Đã kiểm ở local bằng `--fake_oom`, giả lập lỗi ở mọi batch nhiều câu để ép đi nhánh chia đôi.

### 1c. Lần chạy Kaggle 2 (04/12/2026 01:00, bản sửa 2): bước chạy thử hỏng 0/8 câu

Log: `C:\Users\ADMIN\Downloads\lab-vnese-2.log`.

**Hiện tượng:** `batch of 2 failed (OutOfMemoryError)`, rồi `8/8 ok=0 err=8`. Lệnh `assert` của bước chạy thử đã dừng notebook đúng như thiết kế.

**Nguyên nhân:**
1. Bật mốc thời gian theo từ khiến encoder trả attention của 24 lớp: 24 × 16 × 1500 × 1500 × 2 byte = **1,61 GiB / câu**. Con số này khớp với "Tried to allocate 1.61 GiB" trong log. Vì vậy batch 8 bị OOM.
2. Sau lần OOM đầu, bộ nhớ không được trả, vì lời gọi đệ quy nằm trong khối `except` nên traceback vẫn giữ tensor (13,35 GiB bị chiếm). Do đó câu đơn lẻ cũng OOM.

**Bản sửa 3:**
- Thoát khối `except` trước, gọi `gc.collect()` và `empty_cache()` rồi mới chia đôi batch.
- **Đo bộ nhớ trên câu dài nhất rồi tự chọn batch.**
- Bật `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Cell chạy thử in thêm `nvidia-smi` và nội dung file lỗi.
- Kiểm local (CPU) với `--fake_oom`: 4/4 ok.
- **Chưa kiểm được trên GPU ở local**, vì máy chỉ có torch bản CPU.
- Bản notebook để import: `C:\Users\ADMIN\Downloads\v1a_visec_phowhisper_kaggle_v3.ipynb` (giống hệt file trong `kaggle/`).

### 1d. Lần chạy Kaggle 3 (01:15, bản sửa 3): hỏng ở bước đo bộ nhớ

**Lỗi:** `AttributeError: 'GenerationConfig' object has no attribute 'collect'`. Biến `gc` (generation config) trùng tên module `gc`. Chạy thử local không bắt được vì đoạn này khi đó chỉ chạy trên GPU.

**Bản sửa 4:**
- Đổi tên biến thành `gen_cfg`.
- `gc.collect()` và bước dò bộ nhớ chạy cả trên CPU.
- pyflakes sạch.
- Local: chạy thường 4/4, `--fake_oom` 4/4.
- File để import: `C:\Users\ADMIN\Downloads\v1a_visec_phowhisper_kaggle_v4.ipynb`.

## 2. Kết quả V0 (`outputs/v0_report.txt`)

### 2.1. Nguồn dữ liệu

- Link Google Drive trong README GitHub của ViSEC **đã chết** (Drive trả 404).
- Bản trên HF `hustep-lab/ViSEC` đòi đăng nhập.
- Đã dùng bản sao công khai `Vinh727/HusTep_ViSEC`, có thẻ `cc-by-4.0`. Đây là thẻ **do người đăng bản sao gắn**, không phải giấy phép gốc của HUST. **[CẦN KIỂM với nhóm HUST trước khi công bố dữ liệu dẫn xuất.]**

### 2.2. Quy mô

| Mục | Giá trị |
|---|---|
| Số câu | 5.280, đều 16 kHz |
| Thời lượng | tổng 3,18 giờ; trung vị 1,94 s; từ 1,0 đến 24,7 s |
| Bản ghi lời | **Không có**, nên phải dùng ASR |
| Số người nói | 147 |
| Lớp | neutral 1.507 · angry 1.466 · happy 1.228 · sad 1.079 |

### 2.3. Bảy điểm phải xử lý trong mọi thí nghiệm

1. **Cột `index` không duy nhất:** 4.755 giá trị cho 5.280 dòng. Khoá đúng là tên file wav (`00000`…). Đã sửa trong code.
2. **Một người nói chiếm 42%:** speaker 0 có 2.217 câu, đều là nữ miền Nam. 5 người nói nhiều nhất chiếm 55%. Có thể "speaker 0" là nhãn gộp cho người nói không rõ **[CẦN KIỂM]**.
   - Hệ quả: CV theo người nói có một fold chỉ chứa speaker 0. Phải báo cáo kết quả **cả khi bỏ speaker 0**.
3. **Âm thanh trùng hệt:** 555 dòng trùng, thuộc 277 nhóm.
   - 3 nhóm trùng nhưng **nhãn mâu thuẫn**.
   - 8 nhóm trùng nằm ở **nhiều speaker_id khác nhau**, nên nhãn người nói cũng có lỗi.
   - V1b gộp người nói với nhóm trùng thành thành phần liên thông để làm nhóm CV, bỏ 3 nhóm mâu thuẫn và giữ 1 bản cho mỗi nhóm trùng. Còn lại 4.999 câu trong 145 nhóm.
4. **Vùng miền lệch nặng:** Nam 3.618 câu, Bắc 1.336, **Trung chỉ 326**, trong đó angry 25 và sad 15.
   - Mọi kết luận theo vùng cho miền Trung đều **không đủ mẫu**. Chỉ nên so Bắc với Nam.
5. **Cảm xúc dính với người nói:** 35/147 người nói chỉ có một cảm xúc. Nếu không tách theo người nói, mô hình học "ai nói" thay vì "cảm xúc gì".
6. **Chất lượng âm thanh:** 237 câu bị clip (peak ≥ 0,999); 3 câu có dưới 10% khung hữu thanh.
7. **Một quan sát mô tả, chưa kiểm định:** độ lệch chuẩn F0 trong câu ở miền Bắc (TB 5,35 semitone) cao hơn miền Nam (4,52).
   - Điều này khớp với dự đoán G3 (hệ thanh miền Bắc nhiều đường nét hơn).
   - Nhưng nó **bị gây nhiễu** bởi phân bố cảm xúc và người nói khác nhau giữa hai vùng. V1b sẽ kiểm bằng R² theo vùng.

## 3. Chạy thử PhoWhisper-small (8 câu, CPU)

- **Lần chạy đầu bị lỗi ảo giác lặp:** "a. a. a. …" kéo dài vượt cuối câu. Đã sửa bằng hai cách:
  - giới hạn `max_new_tokens` theo độ dài câu;
  - bỏ các từ có mốc thời gian vượt cuối câu hoặc dài 0 giây, và cắt chuỗi lặp từ 4 lần trở lên.
- **Lời nhìn chung hợp lý**, ví dụ "sao biết được.", "đồng chí bon hôm nay xuất sắc nhất phòng…". Có lỗi chính tả ASR, ví dụ "thu hoạng".
- **Gợi ý sớm cho G2** (mới 8 câu, chưa phải kết quả): làm phẳng F0 làm đổi lời ở một số câu.
  - "dày mạnh cũng đủ can đảm" → "vì vậy mà anh cũng đâu can đảm"
  - "nó có cái mủ này" → "nó có kem gỗ nên"
  - "sao biết được." giữ nguyên.
- Kaggle dùng **PhoWhisper-medium**. Bản small chỉ dùng để kiểm code.
- Mốc thời gian theo từ mượn alignment heads của `openai/whisper-medium`. Độ chính xác ranh giới âm tiết vì vậy chỉ ở mức xấp xỉ. Bước sau nên kiểm bằng MFA trên khoảng 100 câu.

## 4. File

| File | Vai trò |
|---|---|
| `scripts/v0_audit_visec.py` | V0: kiểm dữ liệu, trích F0 (parselmouth, 10 ms) |
| `scripts/v1a_asr_phowhisper.py` | ASR có mốc theo từ; `--cond orig/flat`; chạy lại được (bỏ qua uid đã xong); chia shard |
| `scripts/v1b_tone_f0_analysis.py` | R² của khuôn thanh; ba bộ đặc trưng (a) thô, (b) chỉ do thanh, (c) phần dư; đối chứng chữ (L); thanh giả; bootstrap theo nhóm |
| `kaggle/v1a_visec_phowhisper_kaggle.ipynb` | Notebook Kaggle, có nhúng sẵn `v1a_asr_phowhisper.py`. **Nếu sửa script thì phải nhúng lại** |

**Môi trường local:** Python 3.14, torch CPU, `praat-parselmouth` 0.4.7 và `soundfile` đã cài vào user site. `pyworld` không build được trên 3.14, nên làm phẳng F0 bằng Praat PSOLA thay thế. Chạy với `python -X utf8 -E -P` để tránh lỗi mã hoá cp1252 và để không nạp code từ thư mục hiện hành.
