# Chạy notebook trên Kaggle: notebook nào, input gì, gửi lại gì

Cập nhật 06/12/2026. File notebook nằm ở thư mục `notebooks/` của repo.

## ▶ LỘ TRÌNH CHẠY GẦN NHẤT (cập nhật 07/12/2026 tối)

Mỗi tài khoản chạy **lần lượt từ trái sang phải**. Xong cái nào thì gửi zip cho Claude; Claude cập nhật cây trạng thái và lộ trình. Notebook nằm ở `notebooks/`; **import bản mới nhất** (đã dựng lại 07/12 tối).

| Tài khoản | Đang chạy | Tiếp 1 | Tiếp 2 | Tiếp 3 |
|---|---|---|---|---|
| **1** | `train_TPvi_s7` | **`l3_TPvi`** ¹ | `train_TV` | `train_TV_s7` |
| **2** | `train_TPI2_s7` | **`l3_TP`** ¹ | `train_TPsp` | `train_TPV` → `train_TPV_s7` → `train_TPsp_s7` |
| **3** | (rảnh) → **`train_TPinit_s7`** | **`l3_TPinit`** ¹ | `train_TPviinit` ² → `train_TPviinit_s7` | `train_TPqwen` → `train_TPqwen_s7` (ưu tiên thấp) |

¹ **L3 cần thêm input:** output của notebook `train_{RUN}` (seed 42) **cùng tài khoản**: Add Input → Your Work → Notebooks. Nếu tài khoản đó không phải nơi đã chạy `train_{RUN}` thì đổi sang đúng tài khoản. GPU T4 x2, khoảng 1–1,5 giờ.
² Chạy `TPviinit` **sau khi** Claude đọc xong seed 7 của TPvi và TPinit (theo PREREG_P3: gộp chỉ có ý nghĩa nếu hai hàng đó giữ được).

**Input chung** của mọi `train_*`: chỉ dataset `kaggle-upload-l1`. TPqwen tự tải Qwen2.5-7B từ HuggingFace (Internet bật).

**Gửi lại:**
- `p2_{RUN}_s{seed}_results.zip` cho mỗi notebook train;
- `l3_{RUN}_results.zip` cho mỗi notebook L3.

## Cách làm chung cho mọi notebook

1. Kaggle → **Create → New Notebook** → **File → Import Notebook** → chọn file `.ipynb` trong `notebooks/`.
2. Cột phải → **Session options**:
   - **Accelerator**: theo bảng dưới;
   - **Internet: On**. Bắt buộc, vì notebook tự tải ViSEC, LLaMA-3 và wav2vec2 từ HuggingFace.
3. **Add Input** theo bảng dưới:
   - Dataset: tab *Datasets*, tìm `kaggle-upload-l1`. Ở tài khoản 2 và 3 thì vào mục *Shared with you*.
   - Output của notebook khác: tab *Your Work → Notebooks*.
4. Bấm thẳng **Save Version → Save & Run All (Commit)**. Không cần chạy tay từng cell.
5. Chạy xong → mở version → tab **Output** → tải file zip ghi ở cột cuối → gửi Claude.

Không cần Secrets hay HF token.

## Bảng: notebook → input → gửi lại

| Notebook | Accelerator | Input cần Add | Gửi lại |
|---|---|---|---|
| `align_ctc_visec_kaggle.ipynb` ✅ đã chạy 06/12 | GPU T4 (x1 là đủ) | dataset `kaggle-upload-l1` | `align_ctc.zip` |
| **`align_ctc_large_visec_kaggle.ipynb`** (lần thử lại theo PREREG_ALIGN, model lớn; **bản sửa 07/12 chiều**, import lại) | GPU T4 (x1 là đủ) | dataset `kaggle-upload-l1` | `align_ctc_large.zip` |
| `train_T_s7_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_T_s7_results.zip` |
| `train_TP_s7_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TP_s7_results.zip` |
| `train_TPI3_s7_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPI3_s7_results.zip` |
| `train_TPvi_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPvi_s42_results.zip` |
| `train_TPvi_s7_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPvi_s7_results.zip` |
| `train_TPI2_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPI2_s42_results.zip` |
| `train_TPI2_s7_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPI2_s7_results.zip` |
| `train_TPinit_visec_kaggle.ipynb` (LoRA ít: train tiếp adapter của Thực) | **GPU T4 x2** | dataset `kaggle-upload-l1` (adapter `adapter_fold_5` có sẵn trong đó) | `p2_TPinit_s42_results.zip` |
| `train_TPinit_s7_visec_kaggle.ipynb` | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPinit_s7_results.zip` |
| `train_TPviinit[_s7]` (P3-a) | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPviinit_s{seed}_results.zip` |
| `train_TV[_s7]` (P3-b), `train_TPV[_s7]` (P3-c) | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TV…`, `p2_TPV…` |
| `train_TPsp[_s7]` (P3-e) | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPsp…` |
| `train_TPqwen[_s7]` (P3-f) | **GPU T4 x2** | dataset `kaggle-upload-l1` | `p2_TPqwen…` |
| `l3_{TP,TPinit,TPvi}` (P3-d) | **GPU T4 x2** | dataset `kaggle-upload-l1` **+ output `train_{RUN}` (s42), cùng tài khoản** | `l3_{RUN}_results.zip` |
| `train_TPI3ctc_visec_kaggle.ipynb` ⚠️ | **GPU T4 x2** | dataset `kaggle-upload-l1` **+ output của notebook `align_ctc`** (cùng tài khoản) | `p2_TPI3ctc_s42_results.zip` |
| `train_TPI3ctc_s7_visec_kaggle.ipynb` ⚠️ | **GPU T4 x2** | như trên | `p2_TPI3ctc_s7_results.zip` |

⚠️ **07/12: `align_ctc` (model base) KHÔNG ĐẠT ngưỡng (R² 0,041 < 0,10). Chưa chạy `TPI3ctc`.** Chạy `align_ctc_large` trước; chỉ khi Claude báo ĐẠT mới chạy `TPI3ctc`, với input là output của **`align_ctc_large`**.

~~Chỉ chạy `TPI3ctc` sau khi Claude đọc `align_ctc.zip` và báo căn chỉnh ĐẠT.~~ Notebook này cần output của `align_ctc`, nên chạy ở **cùng tài khoản** đã chạy `align_ctc` (tài khoản 3).

**Trong dataset `kaggle-upload-l1`, notebook dùng:**
- `asr_orig.jsonl` (lời);
- `v1_folds.csv` (chia fold);
- `adapter_fold_5/tokenizer/chat_template.jinja` (khuôn chat).

Notebook **không** cần output của L1, P0 hay I3.

## Chia việc đợt 2 (mỗi tài khoản chạy lần lượt)

| Tài khoản | Thứ tự | Tổng thời gian khoảng |
|---|---|---|
| 1 | `train_T_s7` → `train_TPvi` → `train_TPvi_s7` → `train_TPinit_s7` | 12 giờ |
| 2 | `train_TP_s7` → `train_TPI2` → `train_TPI2_s7` | 9 giờ |
| 3 | ~~`align_ctc`~~ ✅ → ~~`train_TPI3_s7`~~ ✅ → ~~`train_TPinit`~~ ✅ → ~~`align_ctc_large`~~ ✅ **không đạt → KHÔNG chạy `train_TPI3ctc`** | tk3 rảnh: chạy giúp `train_TPinit_s7` nếu tk1 chưa chạy |

## Khi có sự cố

| Thấy gì | Làm gì |
|---|---|
| `DỪNG: cần Accelerator = GPU T4 x2` | Đổi Accelerator sang GPU T4 x2 |
| `DỪNG: không thấy ... trong /kaggle/input` | Chưa Add Input dataset (hoặc output `align_ctc`, với TPI3ctc) |
| Lỗi tải HuggingFace | Kiểm tra Internet: On |
| Cuối log có `CHƯA ĐỦ FOLD` | Chạy version mới của chính notebook đó, **Add Input = output version trước**. Các fold đã xong được bỏ qua |
| Version báo ERROR | Tải log (tab Logs) gửi Claude |
