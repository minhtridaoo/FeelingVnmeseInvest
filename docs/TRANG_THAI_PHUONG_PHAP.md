# Trạng thái các phương pháp — bảng sống

**Cập nhật lần cuối: 07/12/2026 tối.** Claude cập nhật bảng này mỗi khi có kết quả hoặc quyết định mới, cùng với HANDOFF/WORKLOG.

Quy ước:
- Số chính = macro-F1 (%) theo cách sinh chữ (greedy), test gộp 5 fold (4.999 câu ViSEC), CI 95% bootstrap theo nhóm.
- "Sơ bộ" = mới 1 seed. "Cuối" = trung bình 2 seed, đúng PREREG.
- Đoán bừa đều 4 lớp thì khoảng 25.

## 🌳 Cây trạng thái (cập nhật 07/12/2026 tối — đợt 3 sẵn sàng chạy)

```
FeelingVnmeseInvest — LLM + mô tả giọng cho cảm xúc tiếng Việt (ViSEC)
├── 1. Nền
│   ├── V0 kiểm dữ liệu ............................ ✅
│   ├── V1a lời PhoWhisper ......................... ✅
│   ├── G2 làm phẳng F0 phá lời theo thanh ......... ✅ ủng hộ mạnh
│   └── G1 F0 do thanh mang cảm xúc? ............... ✅ không đạt
├── 2. Zero-shot (adapter IEMOCAP của Thực, giữ nguyên)
│   ├── L1 mổ 11 layer ............................. ✅ nút thắt ở đầu vào
│   ├── P0 kiểm rẻ ................................. ✅ không hơn ghép thẳng; không vững khi bỏ speaker 0
│   └── I1 / I3 sửa đầu vào ........................ ✅ không qua được LLM
├── 3. Train trên ViSEC (bảng chính, greedy macro-F1)
│   ├── T chỉ lời .................................. ✅ 35,8 (2 seed)
│   ├── TP lời + giọng ............................. ✅ 41,9 · giọng +6,0 VỮNG
│   ├── TPI3 trừ thanh mức câu ..................... ✅ 42,2 · không khác
│   ├── TPvi prompt tiếng Việt ..................... 🟡 44,9 (s42) · s7 ĐANG CHẠY (tk1)
│   ├── TPI2 mô tả mịn 9 đặc trưng ................. 🟡 42,9 (s42) · s7 ĐANG CHẠY (tk2)
│   ├── TPinit LoRA ít (adapter Thực) .............. 🟡 43,3 (s42) · s7 CHẠY NGAY (tk3)
│   └── TPI3ctc trừ thanh mức âm tiết .............. ⛔ dừng (ALIGN không đạt) → hạn chế
├── 4. Đợt 3 (PREREG_P3; code + notebook xong, đã kiểm local)
│   ├── P3-a TPviinit: TPvi + adapter Thực ......... 📦 sẵn sàng (chạy sau khi có s7 của TPvi/TPinit)
│   ├── P3-b TV: vector giọng THAY chữ ............. 📦 sẵn sàng
│   ├── P3-c TPV: chữ + vector giọng (chính) ....... 📦 sẵn sàng
│   ├── P3-d L3: mổ layer adapter đã train ......... 📦 sẵn sàng (TP, TPinit, TPvi)
│   ├── P3-e TPsp: nhãn có dấu cách (sửa "sad") .... 📦 sẵn sàng
│   └── P3-f TPqwen: mô hình nền Qwen2.5-7B ........ 📦 sẵn sàng (ưu tiên thấp)
└── 5. Viết bài Interspeech 2027 (hạn 09/02/2027) .. ⏳ bắt đầu khi có P3-a/P3-c
```
Ký hiệu: ✅ xong · 🟡 sơ bộ / đang chạy · 📦 sẵn sàng chạy · 🔧 đang viết code · ⏳ chưa tới · ⛔ dừng

## A. Bảng chính: train LoRA trên ViSEC

| Mã | Phương pháp | So với | Kết quả | Trạng thái | Kết luận theo PREREG | Còn lại |
|---|---|---|---|---|---|---|
| **T** | Chỉ lời (Text-SFT) | — | **35,8** | ✅ cuối (2 seed) | Mốc | — |
| **TP** | Lời + mô tả giọng 5 mức (SpeechCue) | T | **41,9**; TP − T **+6,03** [+0,79; +8,23], bỏ speaker 0 +2,34 [+0,30; +4,22] | ✅ cuối | **P2-a: giọng giúp, VỮNG** | — |
| TPs | (đối chứng) tráo mô tả của câu khác | TP | 29,8; TP − TPs +12,11 | ✅ cuối | **P2-b: dùng nội dung mô tả** | — |
| **TPI3** | Mô tả giọng, pitch đã trừ thanh (mức câu) | TP | 42,2; +0,37 [−0,55; +1,79] | ✅ cuối | **P2-c: KHÔNG KHÁC** | — |
| **TPinit** | "LoRA ít": train tiếp adapter IEMOCAP của Thực | TP | 43,3 (s42); +2,24 [+0,17; +3,70], bỏ speaker 0 +1,05 (CI chạm 0) | 🟡 sơ bộ | Đang nghiêng về "có lợi" | **seed 7** (`train_TPinit_s7`) |
| **TPvi** | Prompt + mô tả giọng bằng **tiếng Việt** | TP | **44,9** (s42); **+3,92** [+0,45; +6,62], bỏ speaker 0 +1,29 [+0,17; +2,51] | 🟡 sơ bộ | Đang nghiêng về "tốt hơn" | **seed 7** (`train_TPvi_s7`) |
| **TPI2** | Mô tả mịn: thêm khoảng cao độ, cuối câu lên/xuống, độ trong giọng, ngắt nghỉ | TP | 42,9 (s42); +1,83 [−0,53; +3,56] | 🟡 sơ bộ | Đang nghiêng về "không khác" | **seed 7** (`train_TPI2_s7`) |
| P2B-e | (ngoài LLM) logistic 9 đặc trưng so với 5 | — | +1,05 [+0,28; +2,64]; bỏ speaker 0 +1,59 | ✅ | **Có thông tin mới** (thông tin có, nhưng qua chữ thì LLM chưa dùng thêm) | — |
| TPI3ctc | Trừ thanh **mức âm tiết** (mốc CTC) | TP | — | ⛔ **dừng** | Điều kiện ALIGN không đạt → không chạy | Ghi vào hạn chế |

**So với tiếng Anh (WF1, cùng công thức):** giọng thêm **+7,2** trên ViSEC (bỏ speaker 0 +2,6), so với +1,5 trên IEMOCAP (Thực). Chỉ lời: 36,9 (ViSEC) so với 75,9 (IEMOCAP).

**Dao động theo seed:** từng seed riêng lệch tới khoảng ±1,7 điểm. Ví dụ seed 7 riêng: TP − T = +4,96 (CI chạm 0), TPI3 − TP = +1,74. Vì vậy chỉ kết luận trên trung bình 2 seed.

## B. Phân tích, chưa train (adapter IEMOCAP giữ nguyên)

| Mã | Câu hỏi | Kết quả | Trạng thái |
|---|---|---|---|
| L1 | Thông tin giọng nằm ở layer nào? | Đọc lại được 5 đặc trưng (R² 0,85); giọng thêm khoảng 3 điểm trong biểu diễn, không mất ở layer cuối; chỉ-giọng ≈ logistic 5 số | ✅ |
| P0a–d | LLM có tích hợp giọng hơn ghép thẳng? Lệch nhãn? Hạng thấp? Bỏ speaker 0? | Không hơn ghép thẳng; hiệu chỉnh lấp 56%; r64; **không vững khi bỏ speaker 0** | ✅ |
| I1 | Đặt mô tả trước lời | −0,44 → không đạt | ✅ |
| I3 (zero-shot) | Trừ thanh, không train | Ngoài LLM +1,10 đạt; trong LLM không đạt | ✅ |

## C. Bằng chứng nền và căn chỉnh

| Mã | Kết quả | Trạng thái |
|---|---|---|
| G2 | Làm phẳng F0 phá lời theo thanh (14,8% lỗi chỉ đổi thanh, đối chứng 0,13%) | ✅ ủng hộ mạnh |
| G1 | Phần F0 do thanh mang cảm xúc? | ✅ không đạt |
| ALIGN | R²(thanh) độ dốc F0 âm tiết: PhoWhisper 0,007 / CTC base 0,041 / CTC large 0,025; ngưỡng 0,10 | ⛔ **không đạt → dừng nhánh mức âm tiết** (07/12) |

## D. Việc đang chạy / chờ

- Seed 7: `train_TPvi_s7`, `train_TPI2_s7`, `train_TPinit_s7` → khi có đủ thì chốt P2B-a, P2B-c, P2C-a.
- Hướng mới: DINH_HUONG mục 10 → đã triển khai thành **đợt 3 (PREREG_P3)**; lộ trình chạy ở `docs/KAGGLE_RUNBOOK.md`.
