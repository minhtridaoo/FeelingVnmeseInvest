# P2B: prompt tiếng Việt (TP-vi) và mô tả mịn (I2) — phụ lục của PREREG_P2, khoá trước

**Khoá ngày 06/12/2026, trước khi chạy.** Muốn sửa sau khi xem số thì phải ghi "sửa sau khi xem số" trong WORKLOG.

**Minh bạch:** hai hàng này được thêm **sau khi** đã xem P2 seed 42 (`KET_QUA_P2_2026-12-06.md`). Vì vậy trong bài chúng được ghi là thí nghiệm theo sau, có quy tắc khoá trước, chứ không phải kế hoạch ban đầu. Mọi thiết lập khác giữ như PREREG_P2: công thức train, 5 fold V1, CI bootstrap theo nhóm, kiểm hợp lệ, kết quả chính là greedy, có bản bỏ speaker 0, kết luận cuối trên trung bình 2 seed (42, 7).

## Hai hàng mới

| Run | Builder | Train | Test | Thay đổi đúng một thứ so với TP |
|---|---|---|---|---|
| `TPvi` | `--lang vi` | TP | T, TP, TPs | Hướng dẫn + mô tả giọng bằng tiếng Việt. Nhãn trả lời vẫn `<happy, sad, neutral, angry>`, để cách chấm điểm và thiên lệch của `sad` không đổi |
| `TPI2` | `--desc rich` | TP | T, TP, TPs | Mô tả thêm một câu từ 4 đặc trưng mới, cùng cách chuẩn hoá theo người nói + 5 mức: khoảng cao độ (p90 − p10), hướng cao độ ở 30% khung hữu thanh cuối, độ trong giọng (HNR), mức ngắt nghỉ (tỉ lệ khung hữu thanh). 5 đặc trưng cũ giữ nguyên |

**Vì sao chọn I2 như vậy:**
- P0a và I3 cho thấy mô tả chỉ chở được đúng thông tin của 5 đặc trưng.
- Chia mịn hơn chính 5 đặc trưng đó gần như không thêm gì: logistic trên z là 37,6, trên 5 mức là 37,2.
- Vì vậy I2 thêm **chiều mới** chứ không thêm mức.

## Kiểm hợp lệ (bổ sung)

1. Builder bản mặc định ra examples **y hệt** bản dùng cho P2. Đã kiểm local trên 40 câu.
2. TPvi: mọi prompt chứa `<happy, sad, neutral, angry>` và không chứa câu hướng dẫn tiếng Anh nào (`Please select`, `Speech Descriptions`).
3. TPI2: mỗi đặc trưng mới có NaN ≤ 5%.
4. Các mục của PREREG_P2: 5/5 fold, gen_check (bản greedy) ≥ 90%, loss giảm.

## Quy tắc (greedy, macro-F1, gộp 5 fold; CI 95% bootstrap theo `group`)

| Mã | Câu hỏi | Phép đo | Quy tắc |
|---|---|---|---|
| **P2B-a** | Prompt tiếng Việt có tốt hơn prompt tiếng Anh không? | `TPvi:TP − TP:TP` | **Tốt hơn** nếu CI > 0; **kém hơn** nếu CI < 0; còn lại là **không khác** |
| P2B-b | Với prompt tiếng Việt, giọng còn giúp không? | `TPvi:TP − TPvi:T` và `TPvi:TP − TPvi:TPs` | Như P2-a / P2-b |
| **P2B-c** (chính, phương pháp) | Mô tả mịn có giúp hơn SpeechCue không? | `TPI2:TP − TP:TP` | **Tốt hơn** nếu CI > 0 ở bản đầy đủ. Ghi "vững" nếu CI bản bỏ speaker 0 cũng > 0 |
| P2B-d | Mô hình có dùng nội dung mô tả mịn không? | `TPI2:TP − TPI2:TPs` | Như P2-b |
| P2B-e | Ngoài LLM: 9 đặc trưng có hơn 5 đặc trưng không? | logistic cross-fit trên z: 9 − 5 (log builder + `src/train/feat_baseline.py`, có CI) | **Thông tin mới có thật** nếu CI > 0. Phép này không qua LLM |

**Hai phép so chính** (P2B-a, P2B-c) không hiệu chỉnh đa so sánh. Bài sẽ ghi rõ số phép so.

## Đọc kết quả

| P2B-e (ngoài LLM) | P2B-c (trong LLM) | Hướng |
|---|---|---|
| Có thông tin mới | Tốt hơn | **Đóng góp phương pháp:** mô tả mịn giúp ở tiếng Việt. Đưa vào bảng chính, thử thêm I2 + trừ thanh |
| Có thông tin mới | Không khác | 4 chiều mới có thông tin nhưng mô hình không dùng thêm: lại là nút thắt ở mô tả chữ. Hướng: đưa vector giọng vào thẳng (P3) |
| Không có thông tin mới | Không khác | 4 chiều mới không mang cảm xúc ở ViSEC. Ghi là kết quả âm |
| Không có thông tin mới | Tốt hơn | Lạ. Kiểm lại: có thể do câu dài hơn hoặc do cách viết, không do thông tin |

| P2B-a | Ý nghĩa cho câu "invest tiếng Việt" |
|---|---|
| Tốt hơn | Dùng prompt tiếng Việt làm mặc định cho các hàng sau |
| Không khác | Ngôn ngữ prompt không quan trọng; giữ tiếng Anh để so được với IEMOCAP. Báo TPvi như một đối chứng |
| Kém hơn | LLaMA-3 hiểu hướng dẫn tiếng Việt kém hơn. Nêu trong phần hạn chế; gợi ý mô hình nền mạnh về tiếng Việt |
