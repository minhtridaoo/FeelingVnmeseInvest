# Trạng thái các phương pháp — bảng sống

**Cập nhật lần cuối: 09/12/2026 (lượt 3 xong hết, kể cả TPqwen; thêm kế hoạch B1–B4, P4).** Claude cập nhật bảng này mỗi khi có kết quả hoặc quyết định mới, cùng với HANDOFF/WORKLOG.

Quy ước:
- Số chính = macro-F1 (%) theo cách sinh chữ (greedy), test gộp 5 fold (4.999 câu ViSEC), CI 95% bootstrap theo nhóm.
- "Sơ bộ" = mới 1 seed. "Cuối" = trung bình 2 seed, đúng PREREG.
- Đoán bừa đều 4 lớp thì khoảng 25.

## 🌳 Cây trạng thái (cập nhật 09/12/2026 — lượt 3 xong; kế hoạch ở `ROADMAP.md`, đánh giá ở `docs/DANH_GIA_TONG_THE_2026-12-09.md`)

```
FeelingVnmeseInvest — LLM + mô tả giọng cho cảm xúc tiếng Việt (ViSEC)
├── 1. Nền
│   ├── V0 kiểm dữ liệu · V1a lời PhoWhisper ....... ✅
│   ├── G2 làm phẳng F0 phá lời theo thanh ......... ✅ ủng hộ mạnh
│   └── G1 F0 do thanh mang cảm xúc? ............... ✅ không đạt
├── 2. Zero-shot (adapter IEMOCAP của Thực, giữ nguyên)
│   ├── L1 mổ 11 layer ............................. ✅ nút thắt ở đầu vào
│   ├── P0 kiểm rẻ ................................. ✅ không hơn ghép thẳng; không vững khi bỏ speaker 0
│   └── I1 / I3 sửa đầu vào ........................ ✅ không qua được LLM
├── 3. Train trên ViSEC — bảng chính (greedy macro-F1, TRUNG BÌNH 2 SEED)
│   ├── T chỉ lời .................................. ✅ 35,8
│   ├── TP lời + giọng ............................. ✅ 41,9 · giọng +6,0 VỮNG
│   ├── TPI3 trừ thanh mức câu ..................... ✅ 42,2 · không khác
│   ├── TPvi prompt tiếng Việt ..................... ✅ 44,5 · +2,6 so với TP, VỮNG ⭐ (tốt nhất theo PREREG)
│   │      (chỉ lời cũng +5,7 → lợi chủ yếu nhờ hiểu hướng dẫn tiếng Việt)
│   ├── TPI2 mô tả mịn 9 đặc trưng ................. ✅ 42,1 · không khác (ngoài LLM có tin mới +1,05)
│   ├── TPinit LoRA ít (adapter Thực) .............. ✅ 42,7 · không khác (s42 +2,2 không lặp lại)
│   └── TPI3ctc trừ thanh mức âm tiết .............. ⛔ dừng (ALIGN không đạt) → hạn chế
├── 4. Lượt 3 (PREREG_P3)
│   ├── P3-c TPV: chữ + vector giọng (CHÍNH) ....... ✅ 39,1 · −2,8 so với TP → KHÔNG có lợi (kém hơn)
│   ├── P3-b TV: vector giọng thay chữ ............. ✅ 35,6 · −6,2 → vector KÉM HƠN chữ (vẫn dùng vector: TP−TPs +12)
│   ├── P3-d L3 mổ layer: TPvi, TP ................. ✅ L32 +0,3 / +0,1, CI chứa 0 → train KHÔNG làm giọng trong biểu diễn mạnh hơn
│   ├── P3-e TPsp: nhãn có dấu cách ................ ✅ 46,0 · khoảng cách chấm điểm−greedy 0, sad +16 → SỬA ĐƯỢC LỆCH
│   │      (+4,2 so với TP, vững; nhưng chỉ lời cũng +5,3 → lợi do giải mã; cao nhất hiện có, chọn sau)
│   ├── P3-f TPqwen: Qwen2.5-7B .................... ✅ 43,8 · +2,0 so với TP, không khác (chỉ lời +5,4 vững; giọng thêm bỏ speaker 0 chỉ +0,1)
│   ├── P3-a TPviinit .............................. ⏸ hoãn (TPinit không giúp → gộp mất lý do)
│   └── L3 cho TPinit .............................. ⏸ hoãn (ưu tiên thấp)
├── → Quyết định P3: không TPVvi; bài = BENCHMARK + PHÂN TÍCH (kết quả âm cho vector giọng)
├── 5. Chẩn đoán 09/12 (CPU, docs/layers/CHAN_DOAN_LOI_2026-12-09.md) ✅
│   ├── lỗi chính: vui/buồn dồn về trung tính; 1/2 câu cảm xúc có lời "trung tính"
│   ├── SAU HIỆU CHỈNH trên val: TP 46,3 · TPvi 46,8 (+0,55, không khác) · TPsp 46,3 (0,00) · TV 45,9 · TPqwen 47,5 (+1,27 ✓)
│   ├── giọng giúp thật: +6,76, bỏ speaker 0 +4,29 (vững, cả LLaMA lẫn Qwen)
│   └── 9 đặc trưng câu đã cạn: ghép thêm ngoài LLM ≈ 0 → B1 xong, không hơn
├── 6. P4 (PREREG_P4): embedding SSL + LLM đã hiệu chỉnh — ĐƯỜNG LỐI MỚI
│   ├── notebook ssl_visec (XLS-R 300M, wav2vec2 tiếng Việt) .. 📦 sẵn sàng · khoảng 1 giờ GPU
│   ├── H1 TPqwen+SSL − TPqwen_cal ≥ +1,5, CI > 0 (cả bỏ speaker 0) .. ⏳ chờ ssl_emb.zip
│   ├── TPspvi ...................................... ⛔ bỏ (TPvi, TPsp ≈ TP sau hiệu chỉnh)
│   └── seed 3, PhoBERT, vector ở layer giữa ........ ⏸ để sau
└── 7. Viết bài Interspeech 2027 (hạn 09/02/2027) .. 🔧 nháp từ 22/12; báo cáo cô 10/12
```
Ký hiệu: ✅ xong (2 seed) · 🟡 sơ bộ / đang chạy · 📦 sẵn sàng chạy · 🔧 đang làm · ⏸ hoãn · ⛔ dừng

## A. Bảng chính: train LoRA trên ViSEC

| Mã | Phương pháp | So với | Kết quả | Trạng thái | Kết luận theo PREREG | Còn lại |
|---|---|---|---|---|---|---|
| **T** | Chỉ lời (Text-SFT) | — | **35,8** | ✅ cuối (2 seed) | Mốc | — |
| **TP** | Lời + mô tả giọng 5 mức (SpeechCue) | T | **41,9**; TP − T **+6,03** [+0,79; +8,23], bỏ speaker 0 +2,34 [+0,30; +4,22] | ✅ cuối | **P2-a: giọng giúp, VỮNG** | — |
| TPs | (đối chứng) tráo mô tả của câu khác | TP | 29,8; TP − TPs +12,11 | ✅ cuối | **P2-b: dùng nội dung mô tả** | — |
| **TPI3** | Mô tả giọng, pitch đã trừ thanh (mức câu) | TP | 42,2; +0,37 [−0,55; +1,79] | ✅ cuối | **P2-c: KHÔNG KHÁC** | — |
| **TPinit** | "LoRA ít": train tiếp adapter IEMOCAP của Thực | TP | 42,7; +0,82 [−0,25; +1,42] | ✅ cuối | **P2C-a: KHÔNG KHÁC** (s42 +2,24 không lặp lại) | — |
| **TPvi** | Prompt + mô tả giọng bằng **tiếng Việt** | TP | **44,5**; **+2,61** [+0,40; +3,76], bỏ speaker 0 +1,37 [+0,07; +2,59]. Chỉ lời cũng +5,71 | ✅ cuối | **P2B-a: TỐT HƠN, VỮNG** ⭐ | — |
| **TPI2** | Mô tả mịn: thêm khoảng cao độ, cuối câu lên/xuống, độ trong giọng, ngắt nghỉ | TP | 42,1; +0,26 [−0,82; +0,78] | ✅ cuối | **P2B-c: KHÔNG KHÁC** → vector giọng (P3) | — |
| P2B-e | (ngoài LLM) logistic 9 đặc trưng so với 5 | — | +1,05 [+0,28; +2,64]; bỏ speaker 0 +1,59 | ✅ | **Có thông tin mới** (thông tin có, nhưng qua chữ thì LLM chưa dùng thêm) | — |
| TPI3ctc | Trừ thanh **mức âm tiết** (mốc CTC) | TP | — | ⛔ **dừng** | Điều kiện ALIGN không đạt → không chạy | Ghi vào hạn chế |

**So với tiếng Anh (WF1, cùng công thức, CÙNG CÁCH TÍNH; sửa 07/12):** WF1 trung bình theo fold +4,9 (ViSEC) so với +1,5 (IEMOCAP); WF1 gộp +7,2 so với +2,5, tức khoảng **gấp 3 lần**. Bỏ speaker 0: ViSEC gộp +2,6. (Trước đây ghi "+7,2 so với +1,5" là so WF1 gộp với WF1 trung bình theo fold; xem BAO_CAO_TIEN_DO mục 4.2.) Chỉ lời: 36,9 (ViSEC) so với 75,9 (IEMOCAP).

**Dao động theo seed:** từng seed riêng lệch tới khoảng ±1,7 điểm. Ở lượt 2, cả 3 hàng đều có số seed 42 lớn hơn seed 7 (TPvi +3,9 so với +0,9; TPinit +2,2 so với +0,4; TPI2 +1,8 so với −0,7). Ví dụ seed 7 riêng: TP − T = +4,96 (CI chạm 0), TPI3 − TP = +1,74. Vì vậy chỉ kết luận trên trung bình 2 seed.

## A2. Lượt 3 (PREREG_P3, 2 seed, greedy macro-F1; nguồn `results/P2/agg_round3_final_2seed_greedy/`)

| Mã | Phương pháp | So với | Kết quả | Trạng thái | Kết luận theo PREREG |
|---|---|---|---|---|---|
| **TPV** (P3-c, chính) | giữ mô tả chữ + 4 token vector giọng | TP | 39,1; **−2,79** [−4,32; −1,42], bỏ speaker 0 −2,95 | ✅ cuối | **Không có lợi (kém hơn)** |
| **TV** (P3-b) | 4 token vector giọng **thay** mô tả chữ | TP | 35,6; **−6,24** [−8,26; −1,75]; TV:TP − TV:TPs +11,97 | ✅ cuối | **Vector kém hơn chữ**; mô hình có dùng vector |
| **TPsp** (P3-e) | đích `<answer> {nhãn}</answer>` có dấu cách | TP | **46,0**; khoảng cách chấm điểm − greedy 0,00 (TP 3,70); F1 sad 23,8 → 40,2; TPsp − TP +4,15 [+1,57; +5,47], bỏ speaker 0 +2,64 | ✅ cuối | **Sửa được lệch** (hiệu macro chỉ mô tả) |
| L3 (P3-d) | probe theo layer, adapter đã train so với chưa train | — | L32 hiệu của hiệu: TP +0,34 [−2,34; +2,00]; TPvi +0,10 [−2,51; +1,22] | ✅ | **Không** mạnh hơn |
| TPqwen (P3-f) | Qwen2.5-7B-Instruct | TP | 43,8; +1,95 [−0,84; +3,42]; chỉ lời +5,37 [+1,03; +7,47]; TP − T trong mô hình +4,16 (CI chạm 0), bỏ speaker 0 +0,11. gen_check thấp do `repetition_penalty` mặc định của Qwen, số lấy greedy dựng lại | ✅ cuối | chỉ mô tả: không khác |

Câu chuyện theo PREREG_P3: P3-c không có lợi + P3-b kém hơn → **"LLM dùng chữ tốt hơn vector khi dữ liệu ít; kết quả âm"** → không viết TPVvi; bài benchmark + phân tích. TPsp: chỉ lời cũng +5,25 → lợi chủ yếu nhờ giải mã đúng nhãn `sad`; TPsp − TPvi +1,53 [+0,04; +2,64] (chọn sau, chỉ mô tả).

## A3. Sau hiệu chỉnh (chẩn đoán 09/12, chỉ mô tả; nguồn `results/DIAG/recalibrated_all.csv`)

| Cấu hình | greedy | sau hiệu chỉnh | − TP (hiệu chỉnh) [CI] | bỏ speaker 0 |
|---|---|---|---|---|
| T | 35,84 | 39,49 | −6,76 [−8,44; −2,75] | −4,29 |
| TP | 41,87 | 46,25 | — | — |
| TPvi | 44,48 | 46,80 | +0,55 [−0,35; +1,33] | +0,47 |
| TPsp | 46,01 | 46,26 | 0,00 [−1,32; +0,61] | −0,52 |
| TV / TPV | 35,62 / 39,08 | 45,85 / 44,65 | −0,40 / −1,60 | −1,34 / −1,98 |
| TPI3 / TPI2 / TPinit | 42,2 / 42,1 / 42,7 | 46,08 / 44,82 / 46,35 | −0,18 / −1,44 / +0,10 | |
| **TPqwen** | 43,82 | **47,52** | **+1,27 [+0,44; +3,02]** | +1,92 |

Kết luận đã khoá theo greedy (bảng A, A2) **giữ nguyên**; bảng này là phân tích thêm (sau khi xem số), phải ghi rõ trong bài.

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

- Chờ Trí quyết: có chạy TPspvi (2 seed, cần phụ lục PREREG) không.
- Hướng mới: DINH_HUONG mục 10 → đã triển khai thành **đợt 3 (PREREG_P3)**; lộ trình chạy ở `docs/KAGGLE_RUNBOOK.md`.
