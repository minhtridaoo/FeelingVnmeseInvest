# Kết quả ALIGN (căn chỉnh CTC, lần 1) và kiểm hợp lệ TPinit — 07/12/2026

**Trạng thái:** `EXECUTED`.
- ALIGN đọc theo `PREREG_ALIGN.md`.
- TPinit mới có seed 42, chỉ kiểm hợp lệ và xem số **sơ bộ**. Kết luận P2C cần thêm seed 7.

## 1. ALIGN lần 1: `nguyenvulebinh/wav2vec2-base-vietnamese-250h`

**Nguồn:** `Downloads/align_ctc.zip`. File nhỏ đã chép vào `results/ALIGN/base/`.

**Kiểm hợp lệ:** cả 3 mục đạt.
- Ký tự có trong vocab: 100%.
- Câu căn chỉnh hỏng: 0/4.999.
- Âm tiết có ≥ 3 điểm hữu thanh: 95,7% (ngưỡng ≥ 70%).
- Âm tiết: 41.876, trung vị 0,10 s (CTC chỉ bắt phần lõi của âm tiết).

**So với mốc PhoWhisper, trên cùng tập câu** (`v1c --syllables`):

| | R²(thanh) của độ dốc | R²(thanh × vùng) | Độ dốc TB: sắc / huyền / nặng | R²(cảm xúc) của độ dốc |
|---|---|---|---|---|
| PhoWhisper (cũ) | 0,007 | 0,020 | +0,02 / −1,56 / **+0,58** (sai dấu) | −0,001 |
| **CTC base** | **0,041** | 0,058 | **+1,64 / −2,65 / −2,17** (đúng dấu) | 0,002 |

| Mã | Quy tắc | Kết quả |
|---|---|---|
| **ALIGN-a** | R²(thanh) độ dốc ≥ 0,10 | 0,041 → **KHÔNG ĐẠT** (dù gấp khoảng 6 lần PhoWhisper) |
| **ALIGN-b** | sắc > 0, huyền < 0, nặng < 0 | **ĐẠT** |

**Đọc theo PREREG:** ALIGN-a không đạt, nên phải thử **một lần** với `nguyenvulebinh/wav2vec2-large-vi-vlsp2020`, cùng quy tắc (notebook `align_ctc_large_visec_kaggle.ipynb`). **Chưa chạy TPI3ctc.**

**Ghi chú:**
- Con số thử trên 8 câu (0,28) quá lạc quan. Ngưỡng 0,10 đã khoá trước, không đổi.
- Âm tiết CTC rất ngắn (0,10 s), vì CTC "nhọn" và chỉ bắt khung của ký tự. Hình dạng thanh có thể kéo dài hơn phần này. Đây là giải thích *có thể*, chưa kiểm.
- Không chỉnh cách lấy khung sau khi đã xem số, vì PREREG chỉ cho phép đổi model.

## 2. TPinit (train tiếp adapter của Thực), seed 42: kiểm hợp lệ

| Mục (PREREG_P2 + P2C) | Kết quả |
|---|---|
| 5/5 fold, mỗi điều kiện đủ 4.999 câu | ✅ |
| gen_check (greedy) ≥ 90% | ✅ 80/80. Chấm điểm nhãn: 72/80 (lệch `sad` như P2) |
| `init_adapter_cfg` r16, α32, 7 module | ✅ |
| Loss bước đầu TPinit < TP cùng fold | ✅ 0,11–0,22 so với 0,74–1,08: adapter đã được nạp và đã biết khuôn trả lời |
| Loss cuối < loss đầu ở mọi fold | ⚠️ **Fold 2 không đạt về hình thức** (0,111 → 0,126) |

**Fold 2:**
- Loss "đầu" là của bước 1, tức một batch 16 câu, nên nhiễu.
- Từ bước 10, loss giảm đều: 0,168 → 0,193 (bước 20) → khoảng 0,12 (bước 190–226).
- Điểm test fold 2 bình thường: macro-F1 TP 41,4.
- Kết luận: mô hình vẫn học. Mục kiểm hỏng vì nó so với một batch nhiễu, không phải vì không train. Ghi lại ở đây như một sai lệch so với quy tắc, **không** chạy lại.

**Số sơ bộ** (greedy macro-F1, seed 42; quy tắc P2C chỉ kết luận trên 2 seed):

| Phép so | Đầy đủ | Bỏ speaker 0 |
|---|---|---|
| P2C-a `TPinit:TP − TP:TP` | +2,24 [+0,10; +3,72] | +1,05 [−0,12; +2,29] |
| P2C-b `TPinit:TP − TPinit:T` | +6,28 [+0,79; +8,79] | +2,21 [+0,08; +4,18] |
| P2C-b `TPinit:TP − TPinit:TPs` | +12,46 [+8,22; +13,76] | +10,29 [+7,71; +12,64] |

→ Nếu seed 7 giữ chiều này, P2C-a sẽ là "có lợi" (chưa "vững" khi bỏ speaker 0).

## 3. Các zip khác của đợt 2 (đã kiểm hợp lệ, chưa đọc quy tắc)

| Zip | 5/5 fold | gen_check greedy | Loss giảm |
|---|---|---|---|
| `p2_T_s7` | ✅ | 79/80 | ✅ |
| `p2_TP_s7` | ✅ | 79/80 | ✅ |
| `p2_TPI3_s7` | ✅ | 79/80 | ✅ |
| `p2_TPvi_s42` | ✅ | 80/80 | ✅ |
| `p2_TPI2_s42` | ✅ | 80/80 | ✅ |

Đã đủ 2 seed cho T, TP, TPI3, nên đọc được **kết luận cuối P2**. TPvi, TPI2, TPinit còn chờ seed 7.

## 4. Cập nhật 07/12 chiều: lần chạy large đầu tiên không hợp lệ

- `align_ctc_large.zip`: R²(thanh) độ dốc 0,000, log-prob/khung −4,36 (base −0,21).
- Kiểm: model large nạp sai, thiếu khối `feature_transform` (xem PREREG_ALIGN, mục "Sai lệch đã ghi"). Đã sửa và kiểm lại.
- **Không tính** lần này. Chạy lại `align_ctc_large` (notebook mới) mới là lần thử lại theo quy tắc. TPI3ctc vẫn chờ.

## 5. ALIGN lần thử lại (hợp lệ): `wav2vec2-large-vi-vlsp2020`, 07/12 chiều

**Nguồn:** `Downloads/align_ctc_large (1).zip` → `results/ALIGN/large/`.

**Kiểm hợp lệ:** đạt.
- Model nạp đúng khối `feature_transform`.
- Log-prob/khung −0,207 (chốt chặn > −1,5).
- Vocab 100%, 0/4.999 câu lỗi, 95,0% âm tiết ≥ 3 điểm hữu thanh. Âm tiết trung vị 0,08 s.

**So 3 cách căn chỉnh, trên cùng tập câu (`v1c --syllables`):**

| Căn chỉnh | R²(thanh) độ dốc | R²(thanh × vùng) | sắc / huyền / nặng (độ dốc TB) |
|---|---|---|---|
| PhoWhisper (mốc từ) | 0,007 | 0,020 | +0,02 / −1,56 / +0,58 ✗ |
| CTC base | **0,041** | 0,058 | +1,64 / −2,65 / −2,17 ✓ |
| CTC large | 0,025 | 0,041 | +1,49 / −1,81 / −1,67 ✓ |

| Mã | Kết quả |
|---|---|
| ALIGN-a (≥ 0,10) | **KHÔNG ĐẠT** ở cả base và large |
| ALIGN-b (dấu sắc/huyền/nặng) | Đạt ở cả hai |

**Đọc theo PREREG:**
- Đã dùng hết lần thử lại. Bước tiếp theo theo quy tắc: **chuyển sang MFA, hoặc bỏ hướng mức âm tiết và ghi vào phần hạn chế.**
- **Không chạy TPI3ctc** (điều kiện P2B-f không thoả).

**Diễn giải (thận trọng):**
- Cả hai model CTC đều cho đúng *chiều* của thanh, tức căn chỉnh không còn vô nghĩa như mốc PhoWhisper.
- Nhưng thanh chỉ giải thích 2,5–4% biến thiên độ dốc F0 âm tiết.
- Có 2 cách giải thích, chưa tách được:
  - (i) đoạn CTC quá ngắn (0,08–0,10 s, chỉ phần lõi), nên không bắt được trọn đường nét thanh;
  - (ii) trong lời nói cảm xúc (diễn), đường nét thanh bị ngữ điệu và cảm xúc làm méo nhiều.
- MFA có thể phân biệt được (i). Còn nếu (ii) đúng thì bản thân điều đó là một phát hiện về tiếng Việt cảm xúc, nhưng cần dữ liệu đọc trung tính để so.
