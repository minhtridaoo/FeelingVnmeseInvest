# ROADMAP — từ kết quả hiện có tới bài nộp (cập nhật 09/12/2026)

Đánh giá đầy đủ (đạt yêu cầu chưa, lỗ hổng, mối đe dọa): `docs/DANH_GIA_TONG_THE_2026-12-09.md`. Sơ đồ pipeline hiện tại + phần cải tiến: `PIPELINE.md`. ROADMAP cũ (04–07/12): `docs/history/ROADMAP_cu_den_2026-12-08.md`.

## 1. Bài sẽ nói gì (khung "benchmark + phân tích")

**Tên tạm:** *Do LLMs use prosody descriptions for Vietnamese speech emotion recognition? Tone, decoding and where the bottleneck is.*

| # | Đóng góp | Bằng chứng đã có (nguồn) | Độ chắc |
|---|---|---|---|
| C1 | Benchmark đầu tiên "LLM + mô tả giọng bằng chữ" cho tiếng Việt, đặt cạnh IEMOCAP cùng công thức | TP − T +6,03 (`results/P2/agg_final_2seed_greedy/`); khoảng gấp 3 IEMOCAP; 2 mô hình nền (`results/P2/agg_round3_qwen_pred_greedy/`) | vừa: bỏ speaker 0 +2,34; với Qwen +0,11 |
| C2 | Thanh điệu làm hỏng phép "tắt giọng" chuẩn: làm phẳng F0 phá lời tiếng Việt (G2) | 14,8% lỗi chỉ đổi thanh, đối chứng 0,13% (`docs/vietnamese/02_KET_QUA_V1_V2_2026-12-04.md`) | mạnh |
| C3 | Mổ layer: thông tin giọng có trong biểu diễn, mất ở đầu ra | L1 probe hơn đầu ra +6,16 (`docs/layers/KET_QUA_L1_2026-12-04.md`); L3 không đổi sau train (`results/L3/`) | vừa–mạnh |
| C4 | Hai bẫy giải mã + cách sửa: tách token nhãn (`>s`) và phạt lặp mặc định của Qwen | TPsp 46,01, +4,15; khoảng cách chấm điểm − greedy 3,70 → 0,00 (`results/P2/agg_round3_final_2seed_*`) | mạnh |
| C5 | Kết quả âm có kiểm soát: trừ thanh, mô tả mịn, LoRA ít, vector giọng | 2 seed, khoá trước (`docs/TRANG_THAI_PHUONG_PHAP.md`) | mạnh (âm) |

## 2. Việc tiếp, theo thứ tự ưu tiên

> **Cập nhật 09/12 tối (sau chẩn đoán `docs/layers/CHAN_DOAN_LOI_2026-12-09.md`):** việc chính là **P4 = embedding SSL ghép muộn với LLM đã hiệu chỉnh** (`docs/layers/PREREG_P4.md`, `docs/DUONG_LOI_MOI_2026-12-09.md`): 1 notebook `ssl_visec` khoảng 1 giờ GPU, phần còn lại CPU. **B1 đã làm** (ghép muộn 9 đặc trưng: không hơn TP sau hiệu chỉnh). **B2 + B4 = P4.** **P4-a TPspvi: BỎ** (sau hiệu chỉnh TPvi, TPsp ≈ TP). P4-b seed 3, B3 PhoBERT, P4-c, P4-d: để sau. Bảng dưới là kế hoạch cũ 09/12 sáng, giữ để đối chiếu.

Giờ GPU ước theo `docs/KAGGLE_RUNBOOK.md`: một cấu hình train × 1 seed khoảng **3 giờ** trên T4 x2 (5 fold, khoảng 50–70 phút/fold, chạy 2 GPU). Quota Kaggle khoảng 30 giờ/tuần/tài khoản.

| Mã | Việc | Giả thuyết / câu hỏi | Script / notebook cần sửa hoặc tạo | Input | Output | Giờ GPU | Tiêu chí thành công / dừng | Rủi ro |
|---|---|---|---|---|---|---|---|---|
| **B1** | Ghép muộn LLM chỉ lời + logistic đặc trưng giọng | LLM tích hợp giọng (TP) có hơn ghép muộn đơn giản không? | **tạo** `src/baselines/late_fusion.py` (CPU) | điểm 4 nhãn `preds_{val,test}_T.csv` của run T (2 seed) + `prosody.csv` (9 đặc trưng z) | `results/B/late_fusion/` (main_table, contrasts) | **0** (CPU, khoảng 1 buổi) | Mô tả: báo `TP − ghép muộn` kèm CI. Nếu ghép muộn ≥ TP thì viết thẳng "LLM chưa tích hợp giọng tốt hơn ghép muộn" | Học bộ ghép trên val (fold k+1) ít dữ liệu; dùng LR có chuẩn hoá |
| **B2** | **Mốc chỉ dùng âm thanh (SSL)** | Mô hình âm thanh đạt bao nhiêu trên cùng 5 fold? LLM đứng ở đâu? | **tạo** `src/baselines/ssl_probe.py` + `notebooks/make_notebook_ssl.py` → `ssl_visec_kaggle.ipynb` | audio ViSEC (HF `Vinh727/HusTep_ViSEC`, kiểm sha256), `v1_folds.csv` | `results/B/ssl/<model>/` (preds, main_table) | khoảng **1–2** (trích đặc trưng 4.999 câu × 2 mô hình, đóng băng; probe LR/MLP trên CPU) | Có số cho 2 mô hình (emotion2vec, wav2vec2-XLS-R), 5/5 fold. Không có tiêu chí "thắng": để định vị | Nếu SSL ≫ LLM (ví dụ > 55): bài phải định vị rõ là phân tích, không là SOTA |
| **B3** | Mốc chữ: PhoBERT trên lời ASR | LLM chỉ lời (35,8) có kém mô hình chữ nhỏ không? | **tạo** `src/baselines/phobert_ft.py` + notebook | `asr_orig.jsonl`, `v1_folds.csv` | `results/B/phobert/` | khoảng **1–1,5** (2 seed) | Có số 2 seed, 5/5 fold | PhoBERT cần tách từ (VnCoreNLP); dùng bản đã tách sẵn hoặc PhoBERT-v2 |
| **B4** | Ghép SSL + LLM (sau B2) | Giọng dạng embedding SSL ghép muộn với LLM có giúp hơn mô tả chữ không? | mở rộng `late_fusion.py` | điểm LLM + đặc trưng/xác suất SSL | `results/B/fusion_ssl/` | **0** (CPU) | Mô tả | — |
| **P4-a** | **TPspvi** (dấu cách + prompt tiếng Việt), 2 seed | Hai cải tiến vững (TPvi, TPsp) có cộng dồn không? | **viết** `docs/layers/PREREG_P4.md` trước khi chạy; `make_notebook_train.py` thêm cấu hình `TPspvi` (`--lang vi --answer_space`) → `train_TPspvi[_s7]` | dataset `kaggle-upload-l1` | `p2_TPspvi_s{42,7}_results.zip` | khoảng **6** (2 × 3) | **Cộng dồn** nếu `TPspvi − TPsp` và `TPspvi − TPvi` cùng CI > 0 (2 seed). Không thì báo TPsp là hàng tốt nhất (ghi rõ chọn sau) | Prompt tiếng Việt + dấu cách có thể tách token khác; kiểm `score_map` toàn kiểu A trước khi chạy thật (local `tiny_model`) |
| P4-b | Seed 3 (s123) cho T, TP, TPsp (+ TPspvi nếu chạy) | Giảm nhiễu seed (±1,7) cho các hàng chính | notebook `train_*_s123` (thêm seed vào generator) | như trên | `p2_*_s123_results.zip` | khoảng **9–12** | 3 seed, kết luận giữ nguyên dấu | Tốn quota; làm sau B2, P4-a |
| P4-c | (tùy Thực) IEMOCAP chạy lại bằng QLoRA 4-bit / T4 | So tiếng Anh công bằng hơn | notebook của Thực | dữ liệu IEMOCAP của Thực | số WF1/macro-F1 cùng cách tính | khoảng 10 | Có số cùng thiết lập | Phụ thuộc Thực |
| P4-d | (dự phòng) Bơm vector giọng vào layer giữa (L12) | Giọng mạnh nhất ở layer giữa (L1) | sửa `sft_lora.py` (hook layer) + PREREG riêng | như TPV | `p2_TPVmid_*` | khoảng 6 | Chỉ làm nếu B1–B3, P4-a xong trước 20/12 | Rủi ro cao, có thể lại âm |
| W1 | Bổ sung tài liệu tham khảo vào `.bib` của bài | Bài cần trích đủ | tạo `paper_is27/refs.bib` từ `docs/TONG_HOP_DE_TAI_3.md` mục 7 | — | — | 0 | Mọi mục "cần kiểm" đã kiểm | Không bịa tên / tác giả |

## 3. Lịch chạy Kaggle

**Cập nhật 09/12 tối:** chỉ cần **1 notebook** `ssl_visec` (tài khoản nào cũng được; GPU T4 x1; input dataset `kaggle-upload-l1`; khoảng 1 giờ; gửi `ssl_emb.zip`). Bảng dưới là đề xuất cũ (đã thay).

### (cũ) Đề xuất tuần 09–15/12

Claude viết code + PREREG + kiểm local trước, Trí import notebook rồi chạy. Mỗi tài khoản chạy từ trái sang phải.

| Tài khoản | 1 | 2 | 3 | Tổng |
|---|---|---|---|---|
| **1** | `train_TPspvi` (3 giờ) | `train_TPspvi_s7` (3 giờ) | `train_TPsp_s123` (3 giờ) | khoảng 9 giờ |
| **2** | `ssl_visec` (1–2 giờ) | `phobert_visec` (1–1,5 giờ) | `train_T_s123` (3 giờ) | khoảng 6–7 giờ |
| **3** (`ojanek`, Claude xem được) | `train_TP_s123` (3 giờ) | (TPspvi_s123 nếu P4-a cộng dồn) | — | 3–6 giờ |
| máy (CPU) | B1 ghép muộn | B4 (sau B2) | hình cho bài | 0 |

**Điều kiện trước khi chạy:** `PREREG_P4.md` khoá (P4-a, P4-b, B1–B4: quy tắc đọc); notebook mới qua kiểm local.

## 4. Lịch tới hạn nộp

| Tuần | Việc |
|---|---|
| 09/12 – 10/12 | Báo cáo cô (slide 10/12); hỏi các câu ở `BAO_CAO_TIEN_DO_2026-12-10.md` mục 9.3 |
| 10/12 – 14/12 | PREREG_P4 + code B1–B3 + notebook TPspvi; B1 chạy CPU; Trí chạy Kaggle theo mục 3 |
| 15/12 – 21/12 | Đọc kết quả; chốt bảng chính; hình; đọc related work (ICASSP 2024 pitch-fusion, arXiv 2604.01711) |
| 22/12 – 04/01 | Nháp đủ 4 trang |
| 05/01 – 18/01 | Cô + Thực góp ý; sửa |
| 19/01 – 08/02 | Định dạng ISCA, kiểm lại hạn nộp; bản cuối |
| **09/02/2027** | **Nộp Interspeech 2027**; trượt thì sửa và nộp SoICT / KSE / RIVF 2027 |

## 5. Khả năng đăng bài (ước lượng cảm tính, không phải số liệu)

- **Interspeech 2027:** với kết quả hiện tại khoảng 1/4–1/3. Có B1–B3 + TPspvi + viết theo khung phân tích: khoảng 1/3–1/2.
- **SoICT / KSE / RIVF (Scopus):** khả năng cao, nhất là khi có mốc mạnh.
- **Rủi ro lớn nhất:** logistic trên 9 con số giọng (38,7) đã hơn LLM chỉ lời (35,8) (`results/P2/runs_r3/TPV_s7/build_report.txt`), và chưa có mốc âm thanh. Phải có B1–B3 để trả lời "LLM thêm được gì".
