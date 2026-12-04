# P0 + I1: quy tắc khoá trước

**Khoá ngày 04/12/2026, trước khi chạy.** Muốn sửa phải ghi "sửa sau khi xem số" trong WORKLOG.

**Dữ liệu và thiết lập:** giống L1.
- Hidden state của L1, adapter fold_5.
- 4.999 câu ViSEC, chia 5 fold theo V1.
- Probe logistic cân lớp; L2 chọn bằng 1 fold train.
- CI 95% bằng bootstrap theo nhóm 2.000 lần, hiệu số bootstrap ghép cặp.

| Mã | Câu hỏi | Phép đo | Quy tắc |
|---|---|---|---|
| **P0a** | LLM có kết hợp giọng với lời *tốt hơn* phép ghép thẳng không? | Probe [hidden T @L ⊕ 5 đặc trưng z] (chỉ phạt L2 phần hidden), so với probe TP @L, ở L12/16/24/32 | Tại **L32**: nếu (T+z) − TP ≥ −1 điểm (ước lượng điểm) → **"LLM chưa tích hợp hơn ghép thẳng"**, P1 (sửa đầu vào) là ưu tiên 1. Nếu < −1 → LLM có tích hợp |
| **P0b** | Khoảng hở 6,2 điểm giữa probe và đầu ra (H4) có phải chỉ do lệch nhãn không? | Đầu ra 5 nhãn gộp về 4 lớp (happy = logsumexp(happy, excited)); cộng độ lệch 4 tham số, học trên fold train (cross-fit) | Nếu độ lệch lấp **≥ 2/3** khoảng hở (probe@32 − đầu ra thô) → **"khoảng hở là lệch nhãn"**; khi đó P2 chỉ cần cấu hình nhẹ nhất (hiệu chỉnh / đầu đọc) |
| **P0c** | Bộ đọc nhỏ cỡ nào thì đủ? | Probe trên PCA hạng r = 4, 8, 16, 64 (học trên fold train) ở L24, L32 | Chỉ mô tả. Hạng nhỏ nhất đạt ≥ đầy đủ − 1 điểm được dùng để gợi ý r cho LoRA ở P2 |
| **P0d** | Hiệu giọng có đứng vững khi bỏ speaker 0 (44%)? | Bỏ hẳn speaker 0 khỏi train và test, lặp H1 (TP − TPs) ở L4/16/32 | **Đứng vững** nếu CI > 0 ở ≥ 2/3 layer |
| **I1** | Đặt mô tả giọng **trước** hội thoại (token lời "thấy" được giọng) có giúp không? | Dump lại T/TP/TPs (adapter) với `--format desc_first`; probe + đầu ra (thô và hiệu chỉnh) | **Có lợi** nếu probe TP(I1) − TP(gốc) ở **L32** có CI > 0. Đầu ra chỉ để mô tả, vì adapter học khuôn cũ nên đổi khuôn khi zero-shot có thể làm đầu ra tụt |

**Đọc kết quả gộp:**

| Kết quả | Hướng |
|---|---|
| P0a "chưa tích hợp" + I1 không có lợi | Cải thiện **nội dung** mô tả: pitch trừ khuôn thanh (I3), mô tả mịn hơn (I2) |
| P0a "chưa tích hợp" + I1 có lợi | Giữ I1, làm tiếp I3/I2 trên khuôn I1 |
| P0b "lệch nhãn" | P2 bắt đầu bằng hiệu chỉnh và đầu đọc tuyến tính; LoRA chỉ thêm nếu vượt được hai mốc này |
| P0d không đứng vững | Mọi kết luận về giọng phải ghi kèm "phụ thuộc speaker 0"; ưu tiên thêm dữ liệu (VLSP SER) hoặc cân lại theo người nói |
