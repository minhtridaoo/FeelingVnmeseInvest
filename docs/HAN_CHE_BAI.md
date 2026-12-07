# Hạn chế (để viết mục Limitations của bài)

**Cập nhật 07/12/2026.** Mỗi mục ghi: hạn chế là gì, đã giảm nhẹ thế nào, và câu gợi ý để viết.

| # | Hạn chế | Đã làm gì để giảm | Gợi ý câu (tiếng Anh) |
|---|---|---|---|
| 1 | **Chưa kiểm được trừ thanh ở mức âm tiết.** Căn chỉnh âm tiết không đạt ngưỡng khoá trước: R²(thanh) độ dốc F0 = 0,041 (CTC base), 0,025 (CTC large), so với ngưỡng 0,10 (PhoWhisper 0,007). Nhánh TPI3ctc dừng theo quy tắc | CTC sửa đúng chiều của thanh (sắc +, huyền −, nặng −) mà mốc PhoWhisper làm sai. Báo cả 3 con số | "Syllable-level tone normalisation was not evaluated: CTC forced alignment recovered the expected tone-slope signs but tone explained only 2.5–4% of syllable F0-slope variance in emotional speech, below our pre-registered 10% threshold. Whether this reflects short CTC segments or tone-contour distortion in emotional speech is left for future work." |
| 2 | Lời là ASR (PhoWhisper), không phải lời chuẩn | Có cờ làm sạch `unk`; ghi tỉ lệ câu rỗng | "Transcripts are ASR outputs; text-only performance is therefore a lower bound." |
| 3 | **Speaker 0 chiếm 44%** dữ liệu và trọn fold 0 | Mọi phép so báo thêm bản bỏ speaker 0; P2-a vẫn vững (+2,34) | "All contrasts are also reported excluding the dominant speaker." |
| 4 | Chỉ 1 bộ dữ liệu tiếng Việt, là lời diễn; giấy phép ViSEC chưa rõ | — | "Results are from a single acted Vietnamese corpus." |
| 5 | QLoRA 4-bit fp16 trên T4, khác Thực (A100) | Cùng siêu tham số; ghi rõ | "Our Vietnamese runs use 4-bit QLoRA; the English reference uses the same recipe at higher precision." |
| 6 | **Thiên lệch do tách token nhãn:** `sad` của LLaMA-3 là `>s`, khác nhánh 3 nhãn còn lại, nên sinh chữ greedy đoán ít `sad` (F1 khoảng 22 so với 42) | Báo cả greedy (chính) và chấm điểm nhãn (phụ, cao hơn 4–5 điểm, cùng chiều) | "Greedy decoding under-predicts 'sad' due to label tokenisation; we report both greedy and constrained label scoring." |
| 7 | Dao động theo seed (±1,7 điểm) | Quy tắc kết luận trên trung bình 2 seed | "Conclusions use the average of two seeds; per-seed results are in the appendix." |
| 8 | Ngưỡng 5 mức và khuôn thanh tính trên toàn bộ dữ liệu, không dùng nhãn (transductive) | Không dùng nhãn; ghi rõ | "Feature binning is label-free but computed on the full corpus." |
| 9 | Một số hàng (TP-vi, I2, TPinit) thêm **sau khi** xem P2 seed 42 | Có quy tắc khoá trước riêng (PREREG_P2B/C); ghi rõ là thí nghiệm theo sau | "Rows X–Y are follow-up experiments pre-registered after the first results." |
| 10 | Mô hình nền chỉ có LLaMA-3-8B | — | "We use a single base LLM to stay comparable with the English reference." |
