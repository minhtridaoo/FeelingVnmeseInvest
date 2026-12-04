# I3: pitch đã trừ khuôn thanh điệu (quy tắc khoá trước)

**Khoá ngày 04/12/2026, trước khi chạy.** Muốn sửa sau khi xem số thì phải ghi "sửa sau khi xem số" trong WORKLOG.

## Ý tưởng

Mô tả giọng của SpeechCueLLM tính pitch trên F0 của cả câu. Ở tiếng Việt, F0 gồm hai phần: phần do thanh điệu (thanh của từng âm tiết) và phần ngữ điệu (có thể mang cảm xúc). I3 trừ phần do thanh trước khi tính `u_f0_mean` và `u_f0_std`. Volume, rate và khuôn prompt giữ nguyên như L1.

**Cách tính** (builder `--pitch tone_residual`):
- F0 đổi sang semitone so với trung vị F0 của người nói.
- Lấy 5 điểm (10/30/50/70/90%) trong mỗi âm tiết, theo mốc thời gian từ của PhoWhisper.
- Khuôn thanh = trung bình theo (vùng, thanh, điểm), học cross-fit trên 4 fold còn lại, giống V1b. Nếu nhóm (vùng, thanh) có ít hơn 20 âm tiết thì dùng khuôn theo (thanh, điểm).
- Đặc trưng pitch mới = trung bình và độ lệch chuẩn của phần dư, sau đó chuẩn hoá theo người nói và chia 5 mức như L1.

**Dự đoán trước:** hiệu nhỏ (khoảng ≤ 1 điểm). Lý do:
- Ở V1, dãy thanh chỉ giải thích khoảng 11% biến thiên F0 trong câu.
- Ở G1, phần do thanh gần như không mang cảm xúc.

Vậy trừ khuôn thanh chủ yếu là bỏ một phần nhiễu nhỏ. Nếu kết quả âm tính thì vẫn có ích cho paper: nó cho thấy ở mức thống kê câu, thanh điệu không che ngữ điệu cảm xúc.

## Thiết lập

- Giống L1 và P0:
  - adapter fold_5;
  - 4.999 câu ViSEC, 5 fold V1;
  - probe logistic cân lớp, pool `last`;
  - CI 95% bằng bootstrap theo nhóm 2.000 lần, hiệu số bootstrap ghép cặp.
- Dump 3 điều kiện: TP, TPs, P (adapter). Không dump T, vì T không có mô tả nên giống hệt L1.
- So với L1 (khuôn gốc, pitch thô) trên cùng câu và cùng fold.

## Kiểm hợp lệ (notebook DỪNG nếu sai)

1. Tập câu của I3 giống hệt L1.
2. Mức volume (mean, std) và mức rate giống hệt L1 ở **mọi** câu. Chỉ phần pitch được đổi.
3. Người cho mô tả (donor của TPs) giống hệt L1.
4. Câu không có điểm pitch hợp lệ (mô tả bỏ phần pitch) ≤ 5% (vượt thì cảnh báo, không dừng).
5. Smoke 8 câu: nhãn chấm điểm khớp nhãn sinh chữ ≥ 7/8.

## Quy tắc

| Mã | Câu hỏi | Phép đo | Quy tắc |
|---|---|---|---|
| **I3-a** (chính) | Mô tả pitch mới giúp biểu diễn khi có cả lời? | probe TP(I3) − TP(L1) ở **L32** | **Có lợi** nếu CI > 0 |
| **I3-b** | Khi chỉ có giọng, mô tả mới mang nhiều cảm xúc hơn? | probe P(I3) − P(L1) ở **L32** | **Có lợi** nếu CI > 0 |
| **I3-c** | Ngoài LLM: 5 đặc trưng mới có tốt hơn 5 đặc trưng cũ? | logistic chỉ trên z: z(I3) − z(gốc), cùng 5 fold | **Tốt hơn** nếu CI > 0. Đây là phép so không qua LLM |
| **I3-d** | Ghép thẳng với đặc trưng mới | probe [T ⊕ z(I3)] − [T ⊕ z(gốc)] ở L32 | Chỉ mô tả |
| I3-e | Đầu ra zero-shot | macro-F1 đầu ra TP/TPs/P (thô và hiệu chỉnh lệch nhãn), so với L1 | Chỉ mô tả, vì adapter học trên mô tả pitch thô, nên đổi nghĩa "pitch" có thể làm đầu ra tụt |

Ngoài ra vẫn báo TP − TPs trong I3 ở mọi layer, để xem hiệu giọng còn hay mất.

## Đọc kết quả

| I3-c (ngoài LLM) | I3-a / I3-b (trong LLM) | Hướng |
|---|---|---|
| Tốt hơn | Có lợi | Dùng I3 làm khuôn đầu vào cho P2 (LoRA ít) |
| Tốt hơn | Không có lợi | Thông tin có trong đặc trưng, nhưng 5 mức chữ không chuyển được qua LLM. Làm I2 (mô tả mịn hơn), hoặc ở P2 đưa thẳng vector đặc trưng vào đầu đọc |
| Không tốt hơn | Không có lợi | Ở mức thống kê câu, phần thanh không che ngữ điệu (khớp G1). Ghi là kết quả âm, bỏ I3, làm I2 |
| Không tốt hơn | Có lợi | Lạ. Kiểm lại trước khi tin (ví dụ do phân bố mức pitch đổi, chứ không do nội dung) |

## Giới hạn biết trước

- Mốc thời gian từ PhoWhisper không chính xác. Câu nhiều âm tiết dính trong một "từ" thì chia đều thời gian, nên điểm F0 có thể lệch âm tiết.
- Thanh lấy từ dấu chữ của lời ASR. Lời ASR sai thì thanh cũng sai.
- Khuôn thanh không xét biến thể theo ngữ cảnh (sandhi) và không xét vị trí trong câu.
