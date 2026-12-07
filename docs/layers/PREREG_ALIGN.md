# ALIGN: căn chỉnh âm tiết bằng CTC (wav2vec2 tiếng Việt) — quy tắc khoá trước

**Khoá ngày 06/12/2026, trước khi chạy trên toàn bộ ViSEC.** Muốn sửa sau khi xem số thì phải ghi "sửa sau khi xem số" trong WORKLOG.

**Minh bạch:**
- Trước khi khoá, Claude đã chạy thử trên **8 câu** ở máy để kiểm code.
- Kết quả: R²(thanh) của độ dốc = 0,28 (PhoWhisper −0,05 trên cùng 8 câu); I3 R² khuôn thanh 0,28 (PhoWhisper −0,04).
- 8 câu quá ít để kết luận. Ngưỡng dưới đây đặt theo lý thuyết thanh điệu, không theo số này.

## Vì sao

- V1c (05/12): với mốc thời gian từ PhoWhisper, thanh chỉ giải thích R² = 0,007 độ dốc F0 trong âm tiết, và thanh sắc có độ dốc trung bình 0,02.
- Ở tiếng Việt, thanh quyết định hình dạng F0 của âm tiết. Vậy mốc PhoWhisper không khớp âm tiết thật.
- Mọi phương pháp mức âm tiết (I3, mô tả theo âm tiết) cần căn chỉnh tốt hơn.

## Thiết lập

- **Code:** `src/visec/v1d_ctc_align.py`.
- **Cách làm:**
  - wav2vec2 CTC tiếng Việt (`nguyenvulebinh/wav2vec2-base-vietnamese-250h`, giấy phép CC-BY-NC-SA-4.0, chỉ dùng cho nghiên cứu).
  - Viterbi CTC trên lời PhoWhisper đã làm sạch.
  - Âm tiết = khung đầu đến khung cuối của các ký tự của nó (20 ms/khung).
  - 5 điểm F0 mỗi âm tiết, semitone so với trung vị người nói.
- **Đánh giá:** `src/visec/v1c_syllable_tone_slope.py --syllables v1_syllables.parquet syllables_ctc.parquet`. R² cross-fit 5 fold V1 (trung bình nhóm học trên 4 fold còn lại), trên các câu chung.
- **Chạy trên** toàn bộ 4.999 câu (Kaggle; GPU nhanh hơn nhưng CPU cũng được).

## Kiểm hợp lệ

1. Ký tự của lời có trong vocab ≥ 95% (script tự DỪNG nếu không đạt).
2. Câu căn chỉnh hỏng ≤ 2%.
3. Âm tiết có ≥ 3 điểm hữu thanh ≥ 70%.

## Quy tắc

| Mã | Phép đo | Quy tắc |
|---|---|---|
| **ALIGN-a** (chính) | R²(thanh) của độ dốc F0 âm tiết, mốc CTC | **Đạt** nếu ≥ 0,10, tức ≥ 14 lần mốc PhoWhisper (0,007) |
| **ALIGN-b** | Dấu của độ dốc trung bình theo thanh | **Đạt** nếu sắc > 0, huyền < 0 và nặng < 0 (đúng mô tả thanh điệu chuẩn) |
| ALIGN-c | R²(thanh) của F0 trung bình âm tiết; R²(cảm xúc) của độ dốc | Chỉ mô tả |

## Đọc kết quả

| ALIGN-a | ALIGN-b | Hướng |
|---|---|---|
| Đạt | Đạt | Dùng mốc CTC: (1) chạy **TPI3ctc** (I3 với `--syl_align`, P2B-f); (2) thiết kế mô tả theo âm tiết (kiểu VowelPrompt cho tiếng Việt) trên mốc CTC; (3) chạy lại G1 (V1b) với mốc CTC như phân tích phụ |
| Đạt | Không đạt | Căn chỉnh khớp nhưng F0 có thể lệch quãng tám ở một số người nói. Kiểm lại cách lấy F0 trước khi dùng |
| Không đạt | bất kỳ | Thử **một lần** với `nguyenvulebinh/wav2vec2-large-vi-vlsp2020` (cùng quy tắc). Vẫn không đạt thì chuyển sang MFA, hoặc bỏ hướng mức âm tiết và ghi vào phần hạn chế |

## P2B-f (bổ sung vào PREREG_P2B, chỉ chạy nếu ALIGN-a và ALIGN-b đạt)

| Mã | Phép đo | Quy tắc |
|---|---|---|
| **P2B-f** | `TPI3ctc:TP − TP:TP` (greedy macro-F1; 2 seed) | Như P2-c: **tốt hơn** nếu CI > 0; **kém hơn** nếu CI < 0; còn lại **không khác**. Kèm `TPI3ctc:TP − TPI3:TP`, chỉ mô tả: căn chỉnh tốt hơn có làm I3 khác đi không |

## Sai lệch đã ghi (07/12/2026)

- **Lần thử lại đầu tiên với model large KHÔNG hợp lệ vì lỗi nạp model, không tính là lần thử.**
  - Checkpoint `wav2vec2-large-vi-vlsp2020` có khối `feature_transform` riêng (cần `model_handling.py` của tác giả). `Wav2Vec2ForCTC` chuẩn bỏ qua khối này, nên model ra lời vô nghĩa: log-prob/khung −4,36, R²(thanh) 0,000.
  - Đã kiểm: greedy ra "ĩeeĩzèoớồhzã…" cho câu "chức chủ tịch đó là của anh".
- **Đã sửa** (`v1d_ctc_align.py::load_ctc`): dựng lại đúng khối đó.
  - Sau khi sửa, greedy ra "chức chủ tịch đó là của anh"; 8 câu có log-prob/khung −0,25.
  - Model base cho kết quả giống hệt trước khi sửa.
  - Thêm chốt chặn: DỪNG nếu log-prob/khung < −1,5.
- Không đổi ngưỡng, không đổi phép đo. **Lần chạy large sau khi sửa là lần thử lại duy nhất theo quy tắc.**
- Báo cáo của lần lỗi giữ ở `results/ALIGN/large_LOI_nap_model/`.

## Kết thúc nhánh (07/12/2026, Trí đồng ý)

ALIGN-a không đạt ở cả 2 lần (base 0,041; large hợp lệ 0,025; ngưỡng 0,10). **Dừng hướng mức âm tiết** (TPI3ctc, mô tả theo âm tiết); không thử MFA vì hạn Interspeech. Ghi vào `docs/HAN_CHE_BAI.md` mục 1. Kết quả "CTC sửa đúng chiều thanh nhưng thanh chỉ giải thích 2,5–4%" giữ làm phân tích phụ.
