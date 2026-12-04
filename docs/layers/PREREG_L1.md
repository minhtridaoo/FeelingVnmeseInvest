# L1 — Mổ layer SpeechCueLLM trên tiếng Việt: quy tắc khoá trước

**Khoá ngày 04/12/2026, trước khi có bất kỳ số liệu thật nào.** Chỉ được sửa file này kèm ghi chú "sửa sau khi xem số" trong WORKLOG.

## 1. Câu hỏi

Thực dặn: "cho chạy qua tiếng Việt có giọng kèm text, lưu layer đầu, giữa, cuối, mổ ra phân tích, rồi mới tìm giải pháp (xử lý lại đầu vào + LoRA ít thôi)".

- **Q1.** Khi LLM đọc lời tiếng Việt kèm dòng mô tả giọng, thông tin cảm xúc *riêng của giọng* có xuất hiện trong biểu diễn không? Nếu có thì ở layer nào?
- **Q2.** Thông tin đó còn giữ tới layer cuối không, hay mất dần?
- **Q3.** Mô hình có *đọc* được nội dung dòng mô tả không, tức các mức pitch/volume/rate có giải mã lại được không?
- **Q4.** Biểu diễn có nhiều thông tin hơn đầu ra không? Đây là khoảng hở giữa cái mô hình "biết" và cái nó "nói ra".

## 2. Thiết lập (cố định)

| Mục | Giá trị |
|---|---|
| Mô hình | `unsloth/llama-3-8b-Instruct`, 4-bit nf4, tính toán fp16, đúng như `load_base()` của Thực |
| Adapter | SpeechCueLLM của Thực, **fold_5** (train S1, S3, S4; val S2; test S5; wF1 IEMOCAP 0,789). Chọn theo quy ước IEMOCAP (test S5), **không** chọn theo điểm |
| Biến thể | `adapter`, và `base` (tắt adapter) |
| Dữ liệu | ViSEC, 4.999 câu theo `v1_folds.csv` (đã bỏ audio trùng và nhãn mâu thuẫn), lời ASR PhoWhisper-medium |
| Điều kiện | T (lời + "No speech description…"), TP (lời + mô tả thật), TPs (lời + mô tả của câu khác cảm xúc, ưu tiên cùng người nói), P (lời = "..." + mô tả thật) |
| Layer lưu | 0, 2, 4, 8 (đầu) · 12, 16, 20 (giữa) · 24, 28, 31, 32 (cuối) |
| Vị trí gộp | `last` = token '>' của "<answer>", nơi ra quyết định · `text1` = lời trong ### ### (đứng trước mô tả; chỉ có ở T) · `text2` = lời trong câu hỏi (đứng **sau** mô tả) · `desc` = dòng mô tả |
| Probe | Logistic 4 lớp, cân lớp, L2 chọn bằng 1 fold train; CV ngoài = 5 fold V1, nhóm theo người nói và audio trùng |
| CI | Bootstrap theo nhóm, 2.000 lần; hiệu số được bootstrap ghép cặp |

## 3. Quy tắc quyết định

Tất cả dùng probe macro-F1 với `pool = last` của biến thể `adapter`, trừ khi ghi khác.

| Mã | Phép so | ĐẠT khi |
|---|---|---|
| **H1** (Q1) | F1(TP) − F1(TPs) tại layer 4, 16 và 32, báo riêng từng layer | Cận dưới CI 95% > 0 |
| **H2** (Q2) | [F1(TP) − F1(TPs)]@16 − [F1(TP) − F1(TPs)]@32 | Cận dưới CI 95% > 0, tức thông tin giọng mất ở cuối |
| **H3** (Q3) | R² trung bình khi giải mã 5 đặc trưng giọng (z) từ `desc` của TP, layer 16 | R² > 0,5 |
| **H4** (Q4) | probe@32(TP) − đầu ra LLM(TP), cả hai là macro-F1 4 lớp (excited gộp vào happy) | Cận dưới CI 95% > 0 |

Các so sánh còn lại chỉ để **mô tả**, không dùng để kết luận: TP − T, `text2`, `base`, logit lens, theo vùng, bỏ speaker 0.

## 4. Cách đọc kết quả để chọn giải pháp (bước sau, theo hướng của Thực)

| Kết quả | Hướng giải |
|---|---|
| H3 KHÔNG ĐẠT | Mô hình không đọc được dòng mô tả. **Sửa đầu vào:** mô tả bằng tiếng Việt, rời rạc thô hơn, F0 sau khi trừ khuôn thanh, đặt mô tả cạnh lời |
| H3 ĐẠT, H1 KHÔNG ĐẠT ở mọi layer | Đọc được nhưng không gắn với cảm xúc. **Sửa đầu vào:** F0 trừ khuôn thanh (lý do: kết quả G2), thêm mốc so với người nói |
| H1 ĐẠT ở giữa, H2 ĐẠT | Thông tin giọng mất ở cuối. **LoRA nhẹ** chỉ ở các layer cuối (r = 4 hoặc 8), so với LoRA đầy đủ r = 16 |
| H4 ĐẠT | Mô hình biết nhưng không nói ra. Sửa phần đọc ra: LoRA rất nhẹ ở vài layer cuối, hoặc chỉ đầu ra |

## 5. Giới hạn đã biết trước

- Adapter học trên tiếng Anh (IEMOCAP, 5 nhãn). Trên tiếng Việt đây là chuyển giao zero-shot, nên đầu ra LLM có thể thấp và lệch nhãn. Probe đo *thông tin có trong biểu diễn*, không đo năng lực của adapter.
- Lời là ASR, không phải lời chuẩn. Một số câu vẫn còn mảnh ảo giác.
- Tốc độ nói được tính bằng số âm tiết ASR chia khoảng hữu thanh, khác với IEMOCAP (dùng nguyên âm MFA).
- Speaker 0 chiếm khoảng 42% dữ liệu. Các hiệu chính có báo thêm bản bỏ speaker 0.
- Gộp token `text2` có dính token `."` ở cuối câu. `desc` có dính dấu xuống dòng ở cuối.
- Chỉ dùng 1 adapter (fold_5), nên chưa có biến thiên giữa các adapter.
