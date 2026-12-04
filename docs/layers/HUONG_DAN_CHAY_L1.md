> **Ghi chú 04/12/2026:** tài liệu này viết khi code còn nằm trong worktree `.claude`.
> Trong repo này, script nằm ở `src/`, notebook ở `notebooks/` (`make_notebook_l1.py` đóng notebook).
> Gói upload Kaggle vẫn ở `đề tài 2/ViSEC_VN/kaggle_upload_L1/`.

# L1 — Hướng dẫn chạy trên Kaggle (GPU T4 x2)

Việc: cho adapter SpeechCueLLM (fold_5, Thực train trên IEMOCAP) đọc ViSEC tiếng Việt (lời ASR + mô tả giọng), lưu hidden state ở 11 layer (đầu/giữa/cuối), rồi probe trên GPU. Quy tắc quyết định: `PREREG_L1.md`.

## 1. Tạo dataset trên Kaggle (làm một lần)

1. Kaggle → **Datasets → New Dataset**.
2. Kéo thả **toàn bộ** thư mục:
   `D:\MINHTRIHOCCODE\LABB\workspace\lab cô quý\đề tài 2\ViSEC_VN\kaggle_upload_L1\` (180 MB)
   Thư mục này gồm:
   - `asr_orig.jsonl`
   - `v1_folds.csv`
   - `adapter_fold_5/` (adapter + tokenizer + DONE.json)
3. Đặt tên, ví dụ `visec-l1-inputs`, chọn **Private**, rồi bấm **Create**.

## 2. Mở notebook

1. Kaggle → **Code → New Notebook → File → Import Notebook** → chọn `Downloads\l1_layers_visec_kaggle.ipynb`.
2. Bảng bên phải:
   - **Accelerator = GPU T4 x2**
   - **Internet = On**
   - **Add Input** → chọn dataset vừa tạo.
3. Không cần HF token, vì `unsloth/llama-3-8b-Instruct` là repo công khai.

## 3. Chạy

| Cell | Làm gì | Kết quả đúng |
|---|---|---|
| 1 | Cài thư viện, kiểm GPU | in 2 GPU Tesla T4 |
| 2 | Tải ViSEC, kiểm sha256 | in đúng mã hash, không lỗi |
| 3 | Tìm input, tải trước LLaMA-3-8B (~16 GB) | `base model cached` |
| 4–6 | Ghi 3 script | `Writing ...` |
| 7 | Dựng prompt + đặc trưng giọng | `BUILD OK`, khoảng 4.999 câu × 4 điều kiện |
| 8 | **Chạy thử 8 câu** | `SMOKE OK`. Bảng `gen` và `scored` phải trùng ít nhất 7/8 |
| 9 | Chạy đủ trên 2 GPU (khoảng 1–2 giờ) | 16 file DONE |
| 10 | Kiểm đủ | `DUMP OK` |
| 11 | Probe trên GPU (khoảng 30–60 phút) | `PROBE OK` + mục "QUYẾT ĐỊNH THEO PREREG" |
| 12 | Xem hình, đóng gói | `ALL OK`, tạo ra `l1_results.zip` |

**Cách chạy được khuyên dùng:**
1. Chạy tay cell 1 → 8 (Run từng cell).
2. Thấy `SMOKE OK` thì bấm **Save Version → Save & Run All (Commit)**. Kaggle sẽ tự chạy hết, không sợ tắt trình duyệt, và **giữ lại** hidden state (khoảng 7 GB) cho vòng phân tích sau.
3. Khi chạy xong: vào **Output** của version đó, tải `l1_results.zip` (vài MB).

**Nếu có cell báo `DỪNG` / lỗi:**
- Không chạy tiếp.
- Copy log của cell đó, hoặc tải `dump0.log` / `dump1.log`, rồi gửi cho Claude.
- Cell 9 và cell 11 chạy lại được: phần đã xong sẽ được bỏ qua.

## 4. Gửi lại cho Claude

Gửi file `l1_results.zip`. File gồm:
- `report.txt`
- các bảng `*.csv`
- các hình `fig_*.png`
- `gen_check_shard0.csv`
- log

Claude sẽ đọc kết quả theo `PREREG_L1.md` rồi đề xuất hướng sửa đầu vào hoặc LoRA nhẹ.

## 5. File trong thư mục này

| File | Vai trò |
|---|---|
| `l1_build_inputs.py` | Dựng prompt 4 điều kiện T/TP/TPs/P + đặc trưng Praat (chép từ notebook v3 của Thực) |
| `l1_dump_hidden.py` | Chạy LLaMA + adapter, lưu hidden state, logit lens, điểm nhãn |
| `l1_probe.py` | Probe logistic/ridge trên GPU, bootstrap theo nhóm, vẽ hình |
| `make_notebook.py` | Đóng 3 script vào `l1_layers_visec_kaggle.ipynb` (sửa script thì chạy lại file này) |
| `PREREG_L1.md` | Câu hỏi, thiết lập, quy tắc quyết định khoá trước |

**Đã kiểm ở local** (chỉ việc nhẹ, không tải LLaMA):
- builder chạy trên 40 câu;
- cả pipeline dump → probe chạy với một LLaMA tí hon 8M tham số dùng tokenizer thật;
- vị trí token của lời và mô tả cắt đúng;
- adapter bật/tắt có tác dụng;
- adapter_config có khoá lạ được tự bỏ qua.

**Chưa kiểm:** tốc độ và bộ nhớ thật trên T4. Cell 8 đo phần này.
