# P2C: "LoRA ít" — train tiếp adapter IEMOCAP của Thực trên ViSEC (TPinit) — quy tắc khoá trước

**Khoá ngày 06/12/2026, trước khi chạy.** Muốn sửa sau khi xem số thì phải ghi "sửa sau khi xem số" trong WORKLOG.

## Vì sao

Hướng gốc của Thực (đề cương) gồm 3 bước:
1. Giữ adapter, chạy tiếng Việt, mổ layer: **L1, đã xong**.
2. Xử lý lại đầu vào: **I1, I3, I2, TP-vi**.
3. **LoRA ít trên tiếng Việt**: chính là P2C.

P2 (LoRA mới từ đầu trên ViSEC) là bảng baseline cho bài Scopus. P2C trả lời câu: *học giọng + cảm xúc từ tiếng Anh rồi mới chuyển sang tiếng Việt có lợi hơn học thẳng từ tiếng Việt không?*

**Minh bạch:** P2C được thêm sau khi đã xem P2 seed 42. Nhưng nó thuộc kế hoạch gốc của Thực, chưa được làm, chứ không phải ý mới nghĩ ra sau khi xem số.

## Thiết lập

- **Giống run `TP` (PREREG_P2) ở mọi thứ:** builder mặc định (`--labels visec4`, pitch thô, prompt tiếng Anh), train TP, test T/TP/TPs, 5 fold V1, lr 2e-4, 1 epoch, batch 16, warmup 3%, seed 42 và 7.
- **Chỉ khác một điểm:** LoRA **khởi tạo từ adapter SpeechCueLLM fold_5 của Thực** (`--init_adapter`, r16 α32 trên 7 module, train trên IEMOCAP 5 nhãn), thay vì LoRA mới.
  - Train tiếp toàn bộ tham số LoRA; base vẫn đông cứng (4-bit).
  - Adapter IEMOCAP đã học nhãn `excited`; prompt ViSEC chỉ liệt kê 4 nhãn.
- **Mốc so:**
  - `TP` (LoRA mới, P2);
  - zero-shot của chính adapter này: L1 TP macro-F1 38,7, sau hiệu chỉnh 42,3 (P0b).
- **Kết quả chính:** greedy macro-F1, gộp 5 fold, 2 seed (như PREREG_P2).

## Kiểm hợp lệ

1. Như PREREG_P2: 5/5 fold, gen_check (greedy) ≥ 90%, loss giảm, mỗi nhãn ≥ 1%.
2. `DONE.json` có `init_adapter_cfg` với r = 16, α = 32, 7 module. Log có dòng `train TIẾP từ adapter`.
3. Loss bước đầu của TPinit **thấp hơn** loss bước đầu của TP cùng fold. Nếu không, adapter có thể chưa được nạp: kiểm lại trước khi đọc.

## Quy tắc

| Mã | Câu hỏi | Phép đo | Quy tắc |
|---|---|---|---|
| **P2C-a** (chính) | Khởi tạo từ adapter tiếng Anh có hơn LoRA mới không? | `TPinit:TP − TP:TP` | **Có lợi** nếu CI > 0 ở bản đầy đủ ("vững" nếu bản bỏ speaker 0 cũng > 0); **có hại** nếu CI < 0; còn lại **không khác** |
| P2C-b | Sau khi train tiếp, giọng còn giúp và mô hình còn dùng nội dung mô tả không? | `TPinit:TP − TPinit:T`; `TPinit:TP − TPinit:TPs` | Như P2-a, P2-b |
| P2C-c | Train tiếp có vượt zero-shot của chính adapter đó không? | `TPinit:TP` so với L1 zero-shot (38,7 thô; 42,3 hiệu chỉnh) | Chỉ mô tả: L1 tính trên 5 nhãn rồi gộp `excited` vào `happy`, khác cách chấm |
| P2C-d | Giọng giúp nhiều hơn khi có kiến thức từ IEMOCAP? | `(TPinit:TP − TPinit:T) − (TP:TP − TP:T)` | Chỉ mô tả (hiệu của hiệu, CI rộng) |

## Đọc kết quả

| P2C-a | Câu chuyện |
|---|---|
| Có lợi | **Chuyển giao từ tiếng Anh giúp tiếng Việt:** adapter đã học dùng mô tả giọng ở IEMOCAP là điểm khởi đầu tốt. Đóng góp: công thức "LoRA ít" đúng như hướng của Thực |
| Không khác | Kiến thức IEMOCAP không giúp, cũng không hại. Có thể train thẳng trên tiếng Việt. Nêu như kết quả về khả năng chuyển giao |
| Có hại | Thói quen từ IEMOCAP (ví dụ đoán `excited`, thiên lệch nhãn) cản việc học tiếng Việt. Khớp với P0b (lệch nhãn khi zero-shot). Nêu như hạn chế của chuyển giao |

**Ghi chú về "LoRA ít":** P2C giữ đúng cấu hình adapter của Thực (r16) để chỉ đổi điểm khởi tạo. Phiên bản "ít tham số hơn" (hạng thấp, hoặc chỉ các layer L24–L32 nơi nhãn được đọc ra theo L1) là bước sau, chỉ làm nếu P2C-a "có lợi". Lúc đó cần PREREG riêng.
