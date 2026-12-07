# P3: đợt 3 — gộp hàng tốt, vector giọng vào LLM, mổ layer adapter đã train, sửa lệch nhãn, mô hình nền Qwen — quy tắc khoá trước

**Khoá ngày 07/12/2026, trước khi chạy.** Muốn sửa sau khi xem số thì phải ghi "sửa sau khi xem số" trong WORKLOG.

**Minh bạch:** mọi hàng P3 được đề xuất **sau khi** xem P2 (cuối) và P2B/P2C (sơ bộ seed 42). Trong bài, chúng là thí nghiệm theo sau, có quy tắc khoá trước.

**Thiết lập chung:** như PREREG_P2.
- Công thức train của Thực, 5 fold V1, test T/TP/TPs.
- Kết quả chính: **greedy macro-F1**, gộp out-of-fold, CI 95% bootstrap theo `group`, có bản bỏ speaker 0.
- Kết luận cuối trên **trung bình 2 seed (42, 7)**; seed 42 chỉ là sơ bộ.
- **Mốc so:** TP (P2, 2 seed, 41,87), trừ khi ghi khác.

## Các hàng

| Mã | Run | Khác TP đúng ở | Câu hỏi |
|---|---|---|---|
| **P3-a** | `TPviinit` | prompt tiếng Việt **và** khởi tạo từ adapter IEMOCAP của Thực | Gộp hai thay đổi tốt nhất có cộng dồn không? |
| **P3-b** | `TV` | dòng mô tả chữ được **thay** bằng 4 token vector giọng (9 đặc trưng z → MLP 9→256→4×4096, chuẩn RMS về cỡ nhúng; lr bộ chiếu 1e-3) | Đưa thẳng vector có tốt hơn mô tả bằng chữ không? |
| **P3-c** (chính, phương pháp) | `TPV` | **giữ** mô tả chữ, thêm 4 token vector giọng | Vector có thêm được thông tin mà chữ không chở được không? |
| P3-d | `L3` (phân tích) | mổ layer adapter đã train (TP, TPinit, TPvi) so với adapter IEMOCAP chưa train | Sau khi học tiếng Việt, thông tin giọng trong biểu diễn có mạnh hơn không? |
| P3-e | `TPsp` | đích `<answer> {nhãn}</answer>` (có dấu cách): mọi nhãn cùng nhánh token `>` | Sửa được lệch `sad` khi sinh chữ không? |
| P3-f | `TPqwen` | mô hình nền Qwen2.5-7B-Instruct (khuôn chat của Qwen) | Mô hình nền mạnh tiếng Việt hơn có giúp không? |

## Kiểm hợp lệ

Như PREREG_P2: 5/5 fold; gen_check greedy ≥ 90%; loss giảm (so loss trung bình 10 bước đầu với 10 bước cuối, rút kinh nghiệm fold 2 của TPinit); mỗi nhãn ≥ 1%. Thêm:
- **TV/TPV:**
  - log có `vector giọng: K=4`;
  - `prosody_projector.pt` được lưu;
  - prompt mẫu có đúng 4 token giữ chỗ.
- **TPsp:** `score_map` cả 4 nhãn kiểu A; gen_check theo cách chấm điểm ≥ 95%.
- **TPqwen:** `eot = <|im_end|>`; khuôn chat của Qwen. Qwen cũng tách `sad` thành `>s`, nên dùng greedy như TP.
- **L3:**
  - dump đủ 6/6 (5 adapter + chưa train);
  - mỗi fold probe học trên fold k+1, đoán fold k.
  - Lưu ý biết trước: fold 0 = speaker 0, nên probe của k = 4 chỉ học trên 1 người nói. Cùng cách chia cho cả hai bên nên vẫn so được.

## Quy tắc

| Mã | Phép đo | Quy tắc |
|---|---|---|
| **P3-a** | `TPviinit:TP − TPvi:TP` và `TPviinit:TP − TPinit:TP` | **Cộng dồn** nếu cả hai CI > 0. **Không cộng dồn** nếu không. Kèm `TPviinit:TP − TP:TP` (chỉ mô tả) |
| **P3-b** | `TV:TP − TP:TP` | **Vector tốt hơn chữ** nếu CI > 0; **kém hơn** nếu CI < 0; còn lại **ngang**. Kèm `TV:TP − TV:TPs` (mô hình có dùng vector không; CI > 0 = có) |
| **P3-c** (chính) | `TPV:TP − TP:TP` | **Có lợi** nếu CI > 0 ("vững" nếu bản bỏ speaker 0 cũng > 0); **không khác** nếu CI chứa 0 |
| P3-d | L32: `(TP − TPs)_đã train − (TP − TPs)_chưa train` (probe, hiệu của hiệu) | **Train làm thông tin giọng trong biểu diễn mạnh hơn** nếu CI > 0. Đường theo layer chỉ để mô tả (hình) |
| P3-e | `TPsp:TP − TP:TP` (greedy); và khoảng cách chấm điểm − greedy của TPsp so với TP | **Sửa được lệch** nếu khoảng cách còn ≤ 1 điểm và F1 `sad` (greedy) tăng ≥ 10 điểm so với TP. Hiệu macro-F1 chỉ mô tả |
| P3-f | `TPqwen:TP − TP:TP`; `TPqwen:TP − TPqwen:T` | Chỉ mô tả (khác mô hình nền, khác khuôn chat), báo như bảng phụ |

**Đa so sánh:** P3 có 2 phép so chính là P3-a và P3-c. Không hiệu chỉnh; bài sẽ ghi rõ số phép so.

## Đọc kết quả

| P3-c (TPV) | P3-b (TV) | Câu chuyện |
|---|---|---|
| Có lợi | bất kỳ | **Phương pháp chính:** thêm vector giọng vào cạnh mô tả chữ giúp tiếng Việt. Khớp P2B-e (thông tin có nhưng chữ không chở được) |
| Không khác | Tốt hơn / ngang | Vector thay được chữ nhưng không thêm thông tin. Nút thắt không phải do kênh chữ mà do 5–9 đặc trưng câu đã cạn; cần đặc trưng giàu hơn (ví dụ embedding SSL) |
| Không khác | Kém hơn | LLM dùng chữ tốt hơn vector khi dữ liệu ít (khoảng 2–3,6 nghìn câu). Ghi là kết quả âm |

| P3-a | Bảng chính |
|---|---|
| Cộng dồn | Hàng "ours (best)" = TPviinit (+ TPV nếu P3-c có lợi: để dành cho đợt sau, cần PREREG riêng) |
| Không cộng dồn | Báo riêng TPvi và TPinit; chọn hàng tốt nhất theo trung bình 2 seed, ghi rõ là chọn sau |
