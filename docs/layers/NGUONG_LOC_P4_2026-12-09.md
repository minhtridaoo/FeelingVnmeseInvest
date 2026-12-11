# Ngưỡng của bộ lọc rẻ (trước PREREG_P4) — khoá 09/12/2026, TRƯỚC khi chạy

**Mục đích:** mỗi hướng cải tiến phải qua một phép thử rẻ (CPU trên preds đã có, hoặc dưới 1–2 giờ GPU) thì mới được train đủ 5 fold × 2 seed. File này ghi ngưỡng **trước** khi chạy phép thử; sửa sau khi xem số phải ghi "sửa sau khi xem số" trong WORKLOG.

**Chung cho mọi phép thử CPU:**
- Dữ liệu: preds test + val sẵn có của các run 2 seed (`results/P2/runs_*`), `prosody.csv` (9 đặc trưng z).
- Bộ ghép / hiệu chỉnh chỉ được học trên **fold val (k+1)** của từng fold k (đúng như cách chia khi train), rồi áp lên fold test k. Không học trên test.
- Số chính: macro-F1 greedy, gộp 4.999 câu, gộp 2 seed **như aggregate.py** (trung bình xác suất của 2 seed). Hiệu ghép cặp, CI 95% bootstrap theo `group` (2.000 lần), kèm bản bỏ speaker 0.
- "Qua" = đạt **cả hai**: hiệu ≥ ngưỡng **và** CI > 0; bản bỏ speaker 0 phải > 0 (điểm giữa).

| Mã | Hướng | Phép thử rẻ | So với | Ngưỡng qua |
|---|---|---|---|---|
| F-a | Ghép muộn LLM + đặc trưng giọng | LR trên [log-xác suất 4 nhãn của LLM, 9 đặc trưng z] học trên val | cùng LLM, greedy | **≥ +1,0** |
| F-b | Hiệu chỉnh lệch lớp (bias theo lớp) | cộng bias 4 lớp vào log-xác suất, dò trên val để tối đa macro-F1 | cùng LLM, greedy | **≥ +1,0** |
| F-c | Ghép hai mô hình khác cơ chế (TPvi + TPsp) | trung bình xác suất | TPsp | **≥ +1,0** |
| F-d | LLM có thêm gì so với giọng thuần? | LR chỉ trên 9 đặc trưng z (học trên val) | T (LLM chỉ lời) và TP | mô tả, không có ngưỡng |
| F-e | Mốc âm thanh SSL (cần GPU, khoảng 1–2 giờ) | trích đặc trưng đóng băng + LR học trên val, cùng 5 fold | TPsp | đi tiếp sang ghép SSL + LLM nếu SSL một mình ≥ 40 **hoặc** ghép SSL + TPsp − TPsp ≥ +1,5 (CI > 0) |
| F-f | Prompt tiếng Việt + nhãn có dấu cách (TPspvi) | không có phép thử rẻ có ý nghĩa (cần train) | — | chỉ chạy nếu cô/Trí đồng ý; kết luận theo PREREG_P4 |

**Lưu ý trước:** F-a, F-b, F-c học thêm một bộ nhỏ trên ~700 câu val (fold 4 học trên fold 0 = speaker 0). Nếu qua ở bộ lọc thì PREREG_P4 phải dùng **đúng cách đó** trên 2 seed, không dò thêm.
