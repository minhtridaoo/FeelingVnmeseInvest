# P4: kênh giọng giàu hơn (embedding SSL) ghép muộn với LLM đã hiệu chỉnh — quy tắc khoá trước

**Khoá ngày 09/12/2026, trước khi có embedding SSL.** Muốn sửa sau khi xem số thì phải ghi "sửa sau khi xem số" trong WORKLOG.

**Minh bạch:** P4 được đề xuất **sau khi** xem toàn bộ P2–P3 và bản chẩn đoán `docs/layers/CHAN_DOAN_LOI_2026-12-09.md`. Trong bài, đây là thí nghiệm theo sau, có quy tắc khoá trước.

## 1. Vì sao (truy về chẩn đoán)

| Phát hiện (CHAN_DOAN mục) | Hệ quả cho P4 |
|---|---|
| 9 đặc trưng câu đã được LLM dùng hết: ghép thêm sau hiệu chỉnh khoảng 0 (mục 6) | cần **thông tin giọng mới**, không phải viết lại mô tả |
| Lỗi chính: vui/buồn dồn về trung tính; giọng chỉ giúp giận (mục 1) | đặc trưng câu mang mức kích thích, thiếu tích cực/tiêu cực → thử biểu diễn phổ/âm sắc (SSL) |
| 1/2 số câu có cảm xúc có lời "trông trung tính" (mục 2) | khoảng trống lớn mà chỉ kênh giọng lấp được |
| Sau hiệu chỉnh, giọng vững (+6,76; bỏ speaker 0 +4,29); Qwen hơn TP +1,27 (mục 7) | so sánh phải làm **sau hiệu chỉnh**; mốc chính là **TPqwen đã hiệu chỉnh** |

## 2. Thiết lập (cố định, không dò)

- **Dữ liệu, fold:** 4.999 câu, 5 fold V1 (`results/visec_v0_v2/v1_folds.csv`). Fold test k, val k+1, train 3 fold còn lại.
- **Embedding SSL:** `notebooks/ssl_visec_kaggle.ipynb` (`src/baselines/ssl_embed.py`), đóng băng, trung bình theo thời gian. Mô hình: `facebook/wav2vec2-xls-r-300m` (layer 0, 3, …, 24) và `nguyenvulebinh/wav2vec2-base-vietnamese-250h` (layer 0–12).
- **Probe SSL:** StandardScaler + LogisticRegression (C = 0,5, `class_weight=balanced`), học trên **train** của từng fold → xác suất trên val và test. **Chọn (mô hình, layer) theo macro-F1 trung bình trên val của 5 fold**; không nhìn test.
- **LLM:** preds đã có, gộp 2 seed bằng trung bình xác suất (như `aggregate.py`).
- **Hiệu chỉnh LLM (`X_cal`):** LR (StandardScaler + LogisticRegression, `class_weight=balanced`, C = 1) trên 4 log-xác suất nhãn, học trên val.
- **Ghép muộn (`X+SSL`):** cùng loại LR trên [4 log-xác suất LLM, 4 log-xác suất probe SSL], học trên val.
- **Số chính:** macro-F1 gộp 4.999 câu; hiệu ghép cặp, CI 95% bootstrap theo `group` (2.000 lần); luôn kèm bản bỏ speaker 0.
- **Chạy:** `python src/baselines/ssl_fusion.py --root . --emb results/B/ssl_emb --out results/B/ssl_fusion` (một lần, không chạy lại với cấu hình khác để chọn).

## 3. Bộ lọc (từ `NGUONG_LOC_P4_2026-12-09.md`, F-e)

- **Đi tiếp đọc H1–H5** nếu: probe SSL một mình (lựa chọn theo val) ≥ 40 trên test, **hoặc** `TPsp+SSL − TPsp_cal` ≥ +1,5 với CI > 0. (NGUONG_LOC ghi "so với TPsp"; ở đây so với TPsp **đã hiệu chỉnh**, tức chặt hơn một chút: TPsp 46,01, TPsp_cal 46,26.)
- **Không qua:** ghi "kênh SSL đóng băng không thêm được thông tin"; các hàng H1–H5 vẫn báo nhưng chỉ để mô tả; dừng nhánh phương pháp (xem mục 6).

## 4. Giả thuyết và quy tắc đọc

| Mã | Phép đo | Quy tắc |
|---|---|---|
| **H1 (chính)** | `TPqwen+SSL − TPqwen_cal` | **Hiệu quả thật** nếu hiệu ≥ +1,5, CI > 0 **và** bản bỏ speaker 0 có CI > 0. **Có lợi nhỏ** nếu CI > 0 nhưng hiệu < 1,5 hoặc bản bỏ speaker 0 chứa 0. **Không** nếu CI chứa 0 |
| **H1b (chính)** | `TP+SSL − TP_cal` (LLaMA) | như H1 |
| H2 | `T+SSL − TP_cal` | CI > 0: "SSL thay được mô tả chữ (và hơn)"; CI < 0: "mô tả chữ vẫn mang thứ SSL không có"; còn lại: "tương đương" |
| H3 | `SSL − TP_cal` | chỉ mô tả: định vị LLM so với mô hình âm thanh thuần |
| H4 | F1 lớp vui và buồn của `TPqwen+SSL` so với `TPqwen_cal` | chỉ mô tả; kỳ vọng (không phải quy tắc): vui/buồn tăng nhiều hơn giận |
| H5 | tỉ lệ đúng trên tập "lời trung tính nhưng có cảm xúc" (1.736 câu) | chỉ mô tả |

**Đa so sánh:** 2 phép so chính (H1, H1b). Không hiệu chỉnh; bài ghi rõ.

## 5. Kiểm hợp lệ
- `embed_report.txt` có đủ 4.999 câu, mỗi mô hình có `.npy` không NaN/inf.
- `ssl_fusion.py` in `FUSION OK`; bảng `ssl_layers.csv` có mọi (mô hình, layer).
- Kiểm local đã làm 09/12: embedding giả có tín hiệu ở 1 layer → bước chọn theo val chọn đúng layer đó.

## 6. Quyết định sau P4

| Kết quả | Câu chuyện của bài | Việc tiếp |
|---|---|---|
| H1 **hiệu quả thật** | **Phương pháp:** "LLM hiểu lời + embedding giọng SSL, ghép muộn có hiệu chỉnh" vượt mọi cách đưa giọng vào prompt; lợi tập trung ở vui/buồn (nếu H4 đúng) | Tùy chọn: emotion2vec (cần kiểm cài `funasr`); seed 3 cho LLM; viết bài với hàng "ours" = TPqwen+SSL |
| H1 có lợi nhỏ / chỉ H1b | Bảng chính có thêm hàng ghép SSL; nhấn phân tích | Như trên, ưu tiên viết |
| H1 và H1b **không** | **Bài phân tích:** (1) so sánh LLM-SER bị chi phối bởi lệch giải mã, phải báo cả số đã hiệu chỉnh; (2) giọng giúp thật và vững (+6,8, bỏ speaker 0 +4,3); (3) 9 đặc trưng câu là trần, SSL đóng băng cũng không vượt; (4) G2 | Dừng nhánh phương pháp; viết bài |

## 7. Không làm trong P4 (và vì sao)
- **TPspvi, mô tả giọng tiếng Việt tự nhiên / tương đối:** sau hiệu chỉnh, TPvi và TPsp không khác TP (+0,55 / 0,00), TPI2 / TPI3 / TV cũng không → viết lại cùng 9 con số không có trần để tăng.
- **Bền với ASR:** câu ASR ảo giác kém 4–5 điểm, nhưng lợi của giọng như nhau; không có lời chuẩn để kiểm.
- **Cân bằng lớp khi train:** hiệu chỉnh 20 tham số trên val đã lấy được phần này.
