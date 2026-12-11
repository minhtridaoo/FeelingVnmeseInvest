# Chạy notebook trên Kaggle: notebook nào, input gì, gửi lại gì

Cập nhật 06/12/2026. File notebook nằm ở thư mục `notebooks/` của repo.

## ▶ P4 (09/12 tối): chỉ 1 notebook — `ssl_visec`

Quy tắc: `docs/layers/PREREG_P4.md`. Lý do: `docs/DUONG_LOI_MOI_2026-12-09.md`. Kế hoạch TPspvi / seed 3 trước đó **đã thay** (TPspvi bỏ).

| Notebook | Tài khoản | Accelerator | Input cần Add | Thời gian | Gửi lại |
|---|---|---|---|---|---|
| **`ssl_visec`** (`notebooks/ssl_visec_kaggle.ipynb`, dựng bằng `make_notebook_ssl.py`) | bất kỳ | GPU **T4** (x1 đủ), Internet **bật** | dataset `kaggle-upload-l1` (cần `v1_folds.csv`) | khoảng 30–60 phút | `ssl_emb.zip` (khoảng 150–200 MB) → bỏ vào `results/results full/` |

- Bấm thẳng **Save Version** được; log cuối phải có `ALL OK`. Có `DỪNG` thì gửi log.
- Sau khi có zip, Claude: giải nén vào `results/B/ssl_emb/`, chạy `python src/baselines/ssl_fusion.py --root . --emb results/B/ssl_emb --out results/B/ssl_fusion`, đọc theo PREREG_P4.

## ▶ LƯỢT 3: LỘ TRÌNH CHẠY (cập nhật 07/12/2026 tối)

> **08/12/2026: đã về và đã đọc** l3_TPvi, l3_TP, TV ×2, TPV ×2, TPsp ×2 (`docs/layers/KET_QUA_P3_2026-12-08.md`). TPqwen ×2 cũng đã về và đã đọc (mục 6 của KET_QUA_P3). **Lượt 3 xong hết.** TPVvi **không** chạy (P3-c không có lợi). TPspvi: chờ Trí quyết (cần phụ lục PREREG).

**Import bản notebook mới nhất** trong `notebooks/` (đã dựng lại 07/12 tối). Mỗi tài khoản chạy **lần lượt từ trái sang phải**. Xong cái nào gửi zip cho Claude.

| Tài khoản | 1 | 2 | 3 | Tổng |
|---|---|---|---|---|
| **1** | **`l3_TPvi`** ¹ (khoảng 1–1,5 giờ) | **`train_TPV`** (khoảng 3 giờ) | `train_TPV_s7` | khoảng 7,5 giờ |
| **2** | **`l3_TP`** ¹ (khoảng 1–1,5 giờ) | **`train_TV`** | `train_TV_s7` | khoảng 7,5 giờ |
| **3** | **`train_TPsp`** | `train_TPsp_s7` | `train_TPqwen` → `train_TPqwen_s7` (nếu còn quota) | 6–13 giờ |

**Input cho từng notebook:**

| Notebook | Accelerator | Input cần Add | Gửi lại |
|---|---|---|---|
| `train_TPV`, `train_TPV_s7` | GPU **T4 x2**, Internet bật | dataset `kaggle-upload-l1` | `p2_TPV_s42_results.zip`, `p2_TPV_s7_results.zip` |
| `train_TV`, `train_TV_s7` | GPU T4 x2, Internet bật | dataset `kaggle-upload-l1` | `p2_TV_s42…`, `p2_TV_s7…` |
| `train_TPsp`, `train_TPsp_s7` | GPU T4 x2, Internet bật | dataset `kaggle-upload-l1` | `p2_TPsp_s42…`, `p2_TPsp_s7…` |
| `train_TPqwen`, `train_TPqwen_s7` | GPU T4 x2, Internet bật (tải Qwen2.5-7B, khoảng 15 GB) | dataset `kaggle-upload-l1` | `p2_TPqwen…` |
| **`l3_TPvi`** | GPU T4 x2, Internet bật | dataset `kaggle-upload-l1` **+ output của notebook `train_TPvi` (seed 42)** ¹ | `l3_TPvi_results.zip` |
| **`l3_TP`** | GPU T4 x2, Internet bật | dataset `kaggle-upload-l1` **+ output của notebook `train_TP` (seed 42)** ¹ | `l3_TP_results.zip` |

¹ **Cách thêm output notebook làm input:** trong notebook L3 → **Add Input → Your Work → Notebooks** → chọn notebook `train_TPvi` (hoặc `train_TP`) **bản seed 42**.
- Notebook train đó phải nằm ở **cùng tài khoản** (theo lộ trình cũ: `train_TPvi` chạy ở tk1, `train_TP` ở tk2). Nếu bạn đã chạy ở tài khoản khác thì đổi L3 sang đúng tài khoản đó.
- Bước 3 của notebook tự kiểm: DỪNG ngay nếu không thấy đủ 5 adapter `runs/{RUN}_s42/fold*/adapter`.

**Hoãn (không chạy lượt này):** `train_TPviinit[_s7]` (TPinit không giúp nên gộp mất lý do), `l3_TPinit`, `train_TPI3ctc[_s7]` (đã dừng).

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
