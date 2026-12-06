# P2: train LoRA trên ViSEC (bảng chính) — quy tắc khoá trước

**Khoá ngày 05/12/2026, trước khi chạy.** Muốn sửa sau khi xem số thì phải ghi "sửa sau khi xem số" trong WORKLOG.

## Vì sao

P0 và I3 (zero-shot, adapter IEMOCAP) cho thấy:
- LLM chưa tích hợp giọng hơn phép ghép thẳng;
- hiệu giọng không vững khi bỏ speaker 0;
- hiệu chỉnh nhãn chỉ lấp được 56% khoảng hở so với đầu đọc tuyến tính (`KET_QUA_P0_I1_I3_2026-12-05.md`).

Bài nộp Scopus (Interspeech 2027) cần **bảng train trên tiếng Việt** đặt cạnh IEMOCAP của Thực.

## Thiết lập

| | |
|---|---|
| Dữ liệu | 4.999 câu ViSEC, lời PhoWhisper (ASR), 4 nhãn (happy, sad, neutral, angry) |
| Chia fold | 5 fold V1 (StratifiedGroupKFold). Test fold k, val fold (k+1) mod 5, train 3 fold còn lại (giống Thực: 3/1/1). Val **không** dùng để chọn mô hình |
| Prompt | khuôn speechcue của Thực (`l1_build_inputs.py --labels visec4`), câu hỏi liệt kê đúng 4 nhãn. Khuôn chat lấy từ `adapter_fold_5/tokenizer/chat_template.jinja` |
| Mô hình | LLaMA-3-8B-Instruct (unsloth), **LoRA mới** (không train tiếp adapter IEMOCAP) |
| Công thức | Của Thực: r16, α32, dropout 0,05, 7 module; lr 2e-4; 1 epoch; batch 4 × accum 4; warmup 3%; seed 42 |
| Khác Thực | QLoRA nf4 + fp16 + gradient checkpointing (vì T4). Lịch lr tuyến tính, weight decay 0, AdamW, clip grad 1,0 (file của Thực không ghi; xin notebook v3 để khớp) |
| Chấm điểm | Điểm log 4 nhãn đọc từ logits sau `<answer>` (như L1). `gen_check` 16 câu/fold để đối chiếu với sinh chữ thật |
| Code | `src/train/sft_lora.py`, `src/train/aggregate.py`, `notebooks/make_notebook_train.py` |

**Ba cấu hình chạy song song trên 3 tài khoản Kaggle:**

| Run | Train trên | Chấm trên (test) | Ý nghĩa |
|---|---|---|---|
| `T` | T | T | Text-SFT (R1) |
| `TP` | TP | T, TP, TPs | SpeechCue (R2). T/TPs lúc test = bỏ hoặc tráo mô tả giọng |
| `TPI3` | TP (pitch trừ thanh) | T, TP, TPs | SpeechCue đã trừ thanh (đề xuất của mình) |

## Độ đo

- **Chính:** macro-F1 trên dự đoán out-of-fold gộp 5 fold (giống P0/I3).
- **Phụ:** WF1, để đặt cạnh IEMOCAP. Báo thêm trung bình ± độ lệch chuẩn qua fold, theo cách Thực báo.
- **CI 95%:** bootstrap 2.000 lần theo cột `group`, hiệu ghép cặp trên cùng tập câu.
- Mọi phép so báo cả bản **bỏ speaker 0** (fold 1–4), vì P0d không đứng vững.

## Kiểm hợp lệ (trước khi đọc quy tắc)

1. Đủ 5/5 fold có `DONE.json`, không phải bản `smoke`; số câu test cộng lại = 4.999 cho mỗi điều kiện.
2. `gen_check`: nhãn chấm điểm khớp nhãn sinh chữ ở ≥ 90% câu, gộp mọi fold. Nếu không đạt thì cách chấm điểm không đại diện cho mô hình: chấm lại bằng sinh chữ trước khi đọc.
3. Loss train cuối thấp hơn loss đầu ở mọi fold.
4. Không có nhãn nào bị bỏ hẳn (mỗi nhãn được dự đoán ≥ 1% câu, gộp out-of-fold). Nếu vi phạm thì vẫn đọc, nhưng ghi rõ.

## Quy tắc

| Mã | Câu hỏi | Phép đo (macro-F1, gộp 5 fold) | Quy tắc |
|---|---|---|---|
| **P2-a** (RQ1, chính) | Khi đã train trên tiếng Việt, mô tả giọng có giúp không? | `TP:TP − T:T` | **Giúp, vững** nếu CI > 0 ở cả bản đầy đủ lẫn bản bỏ speaker 0. **Giúp, phụ thuộc speaker 0** nếu chỉ CI bản đầy đủ > 0. **Không thấy** nếu CI chứa 0. **Hại** nếu CI < 0 |
| **P2-b** | Mô hình dùng *nội dung* mô tả, hay chỉ dùng việc có thêm một dòng? | `TP:TP − TP:TPs` | **Dùng nội dung** nếu CI > 0 |
| **P2-c** (RQ2, chính) | Trừ thanh có giúp hơn pitch thô không? | `TPI3:TP − TP:TP` | **Tốt hơn** nếu CI > 0; **kém hơn** nếu CI < 0; còn lại là **không khác** |
| P2-d | Mô tả đã trừ thanh có được dùng không? | `TPI3:TP − TPI3:TPs` và `TPI3:TP − T:T` | Như P2-b và P2-a |
| P2-e | Train có vượt mốc zero-shot không? | `TP:TP` so với P0: 42,3 (hiệu chỉnh) và 44,8 (đầu đọc tuyến tính, L32) | Chỉ mô tả, vì khác số lớp ở đầu ra và khác cách chấm |
| P2-f | Bỏ mô tả lúc test có làm mô hình TP tụt không? | `TP:TP − TP:T` | Chỉ mô tả: cho biết mô hình TP dựa vào mô tả đến đâu |

**Hạt giống (seed):**
- Lần đọc đầu dùng seed 42. Kết luận ở lần này ghi là **sơ bộ**.
- Seed 2 (7) chạy cho cả 3 cấu hình **dù kết quả thế nào**.
- Số trong bài = trung bình xác suất nhãn của 2 seed (softmax điểm nhãn), rồi áp đúng các quy tắc trên. Không chọn seed theo kết quả.

## Đọc kết quả

| P2-a | P2-c | Câu chuyện của bài |
|---|---|---|
| Giúp | Tốt hơn | Bài chính: giọng giúp tiếng Việt, và trừ thanh giúp thêm (đóng góp phương pháp) |
| Giúp | Không khác | Giọng giúp. Ở mức câu, thanh không che ngữ điệu (khớp G1). Đóng góp chính = benchmark + phân tích. Thử mô tả mịn theo âm tiết (cần MFA) |
| Không thấy | Tốt hơn | Pitch thô gây nhiễu ở tiếng Việt, trừ thanh khôi phục phần giúp: câu chuyện "tone or emotion" mạnh nhất |
| Không thấy | Không khác | Phương án lùi: benchmark + phân tích vì sao ("tiếng Anh +1,5 nhưng tiếng Việt ≈ 0"). Dùng P0/L1/G2 để giải thích |
| Hại | bất kỳ | Kiểm lỗi trước khi tin (gen_check, phân bố dự đoán, độ dài prompt) |

## Giới hạn biết trước (ghi trong bài)

- Ngưỡng 5 mức tính trên toàn bộ ViSEC, không dùng nhãn (transductive). Khuôn thanh của I3 học cross-fit theo fold V1, nên có dùng audio của fold test, nhưng không dùng nhãn.
- Lời là ASR (PhoWhisper), không phải lời chuẩn.
- Speaker 0 chiếm 44% dữ liệu và chiếm trọn fold 0.
- QLoRA 4-bit khác Thực (bf16/A100): so với IEMOCAP chỉ ở mức "cùng công thức", không phải cùng phần cứng.
- Mốc thời gian âm tiết của PhoWhisper không đáng tin (R²(thanh) của độ dốc F0 = 0,007). Vì vậy I3 trừ thanh chưa chính xác. Nếu P2-c "không khác" thì chưa bác được ý tưởng; cần I3-MFA (PREREG_ALIGN).
