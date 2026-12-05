# Kết quả P0, một phần (04/12/2026): P0a, P0b, P0c

**Trạng thái:** `EXECUTED` một phần. Lần chạy Kaggle (notebook `ojanek/l1-layers-visec-kaggle-2`, input là output của `ojanek/l1-layers-visec-kaggle`) hỏng ở P0d, nên **P0d và phần phân tích I1 chưa có**. Dump I1 thì đã xong.

**Nguồn:** log `Downloads/l1-layers-visec-kaggle-2.log`, giống hệt `download (5).txt`. Đọc theo `PREREG_P0.md`. Mọi số là macro-F1 4 lớp, adapter fold_5, 4.999 câu, CI 95% bootstrap theo nhóm.

## Lỗi của lần chạy

- **Fold 0 của V1 chứa đúng và chỉ speaker 0:** 2.217 câu; fold 1–4 không có câu nào của speaker 0. Do StratifiedGroupKFold nhóm theo người nói, mà speaker 0 chiếm 44%.
- P0d bỏ speaker 0 thì fold 0 rỗng. `cv_probe` vẫn lặp đủ 5 fold, nên khi chọn λ trên fold validation rỗng thì `macro_f1` gặp mảng rỗng và báo `ValueError: zero-size array`.
- Lúc kiểm tí hon mình không bắt được lỗi này, vì `--quick` chỉ dùng 1 giá trị λ, nên bỏ qua bước chọn λ.
- **Đã sửa:** `cv_probe` và `calibrate` chỉ lặp trên các fold còn dữ liệu, nên P0d chạy với 4 fold. Đã kiểm lại không dùng `--quick`, trên input có fold 0 chỉ chứa speaker 0.
- **Hệ quả cho cách đọc L1:** "bỏ speaker 0 lúc đánh giá" ở L1 thực chất là bỏ nguyên fold 0. Ngoài ra, khi test trên fold 0, probe được train hoàn toàn không có speaker 0.

## P0a: ghép thẳng (pool `last`)

| Layer | T | TP | T+z | TP+z | (T+z) − TP | (TP+z) − TP |
|---|---|---|---|---|---|---|
| 12 | 39,7 | 44,7 | 45,3 | 45,3 | +0,64 [−0,40; +3,08] | +0,56 [−0,06; +2,00] |
| 16 | 40,6 | 44,4 | 46,0 | 45,3 | **+1,57 [+0,84; +2,79]** | +0,83 [+0,06; +1,79] |
| 24 | 40,7 | 44,7 | 45,9 | 45,9 | +1,19 [−0,49; +2,03] | +1,14 [+0,05; +1,79] |
| 32 | 41,0 | 44,8 | 46,0 | 46,0 | +1,18 [−0,25; +2,18] | +1,23 [−0,41; +1,99] |

Chỉ dùng 5 đặc trưng z: 37,6 [32,1; 39,7].

**QUYẾT ĐỊNH P0a (L32):** (T+z) − TP = +1,18 ≥ −1 → **LLM chưa tích hợp giọng tốt hơn phép ghép thẳng.** Theo PREREG, P1 (sửa đầu vào) là ưu tiên 1.

**Đọc thêm (không phải quy tắc khoá trước):**
- Ghép thẳng không thua LLM ở layer nào, và **hơn rõ ở L16** (CI > 0).
- Thêm z vào cả hidden của TP vẫn tăng thêm khoảng 1 điểm, CI > 0 ở L16 và L24. Vậy hidden của TP chưa giữ được trọn 5 đặc trưng ở dạng tuyến tính đọc được, dù mô tả đã nằm trong prompt.

## P0b: hiệu chỉnh nhãn ở đầu ra (gộp 4 lớp, cross-fit)

| | raw | bias | affine |
|---|---|---|---|
| adapter T | 36,4 | 40,3 | 39,8 |
| adapter TP | 39,1 | **42,3** | 42,6 |
| adapter TPs | 35,0 | 37,5 | 35,8 |
| base T | 38,4 | 39,0 | 37,9 |
| base TP | 36,9 | 38,8 | 40,2 |
| base TPs | 35,6 | 36,2 | 34,4 |

- Hiệu giọng ở đầu ra adapter **vẫn còn sau khi hiệu chỉnh:** TP − TPs = +4,83 [+2,95; +5,85]; TP − T = +2,02 [+0,25; +3,08].
- Base sau hiệu chỉnh: TP − T = −0,17 [−1,87; +0,92]. Base không dùng giọng ở đầu ra, kể cả khi đã sửa lệch nhãn.

**QUYẾT ĐỊNH P0b:** probe@32 là 44,8; đầu ra thô là 39,1; sau hiệu chỉnh độ lệch là 42,3. Hiệu chỉnh lấp được **56%** khoảng hở, < 2/3 → **KHÔNG ĐẠT.** Khoảng hở không chỉ do lệch nhãn. Phần còn lại: probe@32 − đầu ra đã hiệu chỉnh = **+2,49 [+1,22; +5,26]**.

**Nghĩa cho P2:** hiệu chỉnh lệch nhãn (không train gì) đã cho +3,2 điểm. Thêm một đầu đọc tuyến tính ở L32 (tức chính probe) thì được thêm khoảng +2,5 điểm. LoRA chỉ đáng làm nếu vượt được mốc 44,8 này.

## P0c: probe hạng thấp (PCA học trên fold train, TP)

| Layer | r4 | r8 | r16 | r64 | đầy đủ |
|---|---|---|---|---|---|
| 24 | 41,7 | 41,3 | 42,5 | 44,2 | 44,7 |
| 32 | 42,1 | 41,6 | 41,6 | 44,1 | 44,8 |

- Theo PREREG: hạng nhỏ nhất đạt ≥ đầy đủ − 1 là **r = 64**, ở cả L24 và L32.
- Chỉ 4 chiều đã đạt khoảng 42, ngang đầu ra đã hiệu chỉnh (42,3). Phần lớn thông tin nằm trong vài hướng; 2–3 điểm cuối cần nhiều chiều hơn.
- Đây là hạng của bộ đọc, **không** phải hạng LoRA. Chỉ dùng để gợi ý: ở P2, thử hạng LoRA nhỏ (4–8) cho đầu đọc, và cân nhắc r ≥ 16 nếu muốn sửa biểu diễn.

## I1: mới có dump, chưa có phân tích

Độ chính xác 4 lớp (acc4) lúc dump, gộp 2 shard, chỉ để tham khảo:

| | T | TP | TPs |
|---|---|---|---|
| I1 (mô tả đặt trước) | khoảng 0,39 | khoảng 0,41 | khoảng 0,37 |

Chưa có macro-F1, chưa có probe, và chưa so với L1. Quy tắc I1 (probe TP(I1) − TP(gốc) ở L32) phải chờ lần chạy lại.

## Việc tiếp

- Chạy lại notebook P0 đã sửa. Kaggle API cho thấy lần hỏng không lưu file output nào, nên phải dump lại I1; tổng cộng khoảng 40 phút.
- Sau đó điền P0d, I1 và đọc bảng "Đọc kết quả gộp" của PREREG_P0.
- **Hướng tạm thời theo P0a + P0b:** sửa đầu vào là ưu tiên 1 (I1, I3, I2). P2 cần thật, không chỉ hiệu chỉnh; mốc phải vượt là 42,3 (hiệu chỉnh) và 44,8 (đầu đọc tuyến tính).
