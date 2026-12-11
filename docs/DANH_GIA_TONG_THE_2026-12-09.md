# Đánh giá tổng thể đề tài 3 sau lượt 3 — đã đạt yêu cầu chưa? (09/12/2026)

> **Cập nhật 09/12 tối:** chẩn đoán `docs/layers/CHAN_DOAN_LOI_2026-12-09.md` cho thấy sau hiệu chỉnh trên val, TPvi và TPsp không khác TP; giọng giúp vững (+6,76, bỏ speaker 0 +4,29); Qwen +1,27. Những chỗ dưới đây gọi TPvi/TPsp là "cải tiến vững" chỉ đúng **theo greedy**. Đường lối mới: `docs/DUONG_LOI_MOI_2026-12-09.md`.

Mọi con số có ghi nguồn. "2s" = trung bình 2 seed (42, 7); macro-F1 greedy gộp 4.999 câu; CI 95% bootstrap theo `group`. Đánh giá này là ý kiến của Claude, có chỗ cảm tính và đã ghi rõ.

## 1. Trả lời ngắn

- **Yêu cầu của đề tài (trả lời 3 câu hỏi nghiên cứu): đạt phần lớn.** RQ1 (giọng có giúp, giúp bao nhiêu so với tiếng Anh) có câu trả lời vững. RQ2 (thanh điệu có cản trở, sửa cách nào) có câu trả lời âm, rõ ràng. RQ3 (nút thắt ở đâu) có bằng chứng từ hai lần mổ layer.
- **Chuẩn một bài hội nghị: chưa đủ.** Thiếu **mốc mạnh ngoài LLM** (mô hình âm thanh SSL, mô hình chữ PhoBERT, ghép muộn đơn giản). Hiệu ứng giọng mong manh khi bỏ speaker 0 và khi đổi mô hình nền. Chỉ có 2 seed, một bộ dữ liệu.
- **Có đăng được không:** hội nghị Scopus trong nước / khu vực: khả năng cao. Interspeech 2027: có cửa nếu bổ sung mốc mạnh và viết theo khung phân tích (ước lượng cảm tính ở `ROADMAP.md` mục 4).

## 2. Đối chiếu với từng câu hỏi nghiên cứu

| RQ | Câu hỏi | Bằng chứng | Mức đạt |
|---|---|---|---|
| RQ1 | Train trên tiếng Việt, mô tả giọng có giúp không, bao nhiêu so với tiếng Anh? | TP − T **+6,03 [+0,79; +8,23]**, bỏ speaker 0 +2,34 [+0,30; +4,22] (`results/P2/agg_final_2seed_greedy/contrasts.csv`). WF1 giọng thêm: ViSEC +4,90 / +7,21 so với IEMOCAP +1,51 / +2,52, khoảng gấp 3 (`docs/history/BAO_CAO_TIEN_DO_2026-12-07.md` mục 4.2) | **Đạt**, kèm hai cảnh báo: phụ thuộc speaker 0; với Qwen2.5 phần giọng thêm bỏ speaker 0 chỉ +0,11 (`results/P2/agg_round3_qwen_pred_greedy/`) |
| RQ2 | Thanh điệu có cản trở? Trừ thanh / mô tả mịn / vector giọng có giúp? | G2: làm phẳng F0 gây 14,8% lỗi chỉ đổi thanh (đối chứng 0,13%) (`docs/vietnamese/02_KET_QUA_V1_V2_2026-12-04.md`). TPI3 +0,37, TPI2 +0,26 (không khác); TV −6,24, TPV −2,79 (kém hơn) (`results/P2/agg_round3_final_2seed_greedy/`); căn chỉnh âm tiết không đạt (R² 0,041 / 0,025 < 0,10) | **Đạt (kết quả âm có kiểm soát)**. Thanh điệu ảnh hưởng ASR rất rõ, nhưng mọi cách "sửa" phía giọng đều không giúp LLM |
| RQ3 | Thông tin giọng nằm ở layer nào, nút thắt ở đâu? | L1: probe hơn đầu ra LLM +6,16; đặc trưng giọng giải mã được R² 0,79 ở L12 (`docs/layers/KET_QUA_L1_2026-12-04.md`). L3: sau train, (TP − TPs) ở L32 không đổi (+0,34 / +0,10) (`results/L3/{TP,TPvi}/l3_contrasts.csv`). TPsp xoá khoảng cách chấm điểm − greedy (3,70 → 0,00) | **Đạt**: nút thắt ở đầu ra / giải mã, không ở biểu diễn |

## 3. Đối chiếu với 6 câu hỏi đã hỏi cô (báo cáo 07/12, mục 9.3)

| # | Câu hỏi | Đã có gì để trả lời | Còn cần cô quyết |
|---|---|---|---|
| 1 | Chốt Interspeech 2027 hay hội nghị trong nước? | Kết quả lượt 3 không có phương pháp thắng; bài dạng phân tích. Interspeech có cửa nhưng rủi ro | Cô chọn: nộp Interspeech trước, trượt thì nộp SoICT/KSE/RIVF? |
| 2 | Bài "benchmark + phân tích" có đủ không? | Đây giờ là hướng duy nhất theo PREREG_P3. Đóng góp C1–C5 ở `ROADMAP.md` mục 1 | Cô thấy C2 (G2) + C4 (bẫy giải mã) + C3 (layer) có đủ "mới" không |
| 3 | Vai trò Thực, có cần chạy lại IEMOCAP bằng QLoRA 4-bit? | Hai bộ số IEMOCAP (a) Drive 28/11 trung bình theo fold, (b) đề tài 2 gộp; khác phần cứng (A100 so với T4 QLoRA) | Đồng tác giả? Có chạy lại IEMOCAP không (khoảng 10 giờ GPU) |
| 4 | Giấy phép ViSEC | Chưa có thông tin mới. Dùng bản sao HF `Vinh727/HusTep_ViSEC` | Cô biết điều kiện công bố không, hay liên hệ tác giả |
| 5 | G2 để trong bài này hay tách bài riêng? | G2 là phát hiện mạnh nhất, đặc thù tiếng Việt; trong bài 4 trang chỉ đủ chỗ cho 1 hình | Đề xuất: giữ trong bài này làm động cơ; bản mở rộng (PSOLA, đối chứng tiếng Anh) để sau |
| 6 | Tài nguyên GPU | Lượt 3 dùng khoảng 25–30 giờ T4 (8 run train × khoảng 3 giờ + 2 L3) trên 3 tài khoản Kaggle; kế hoạch tiếp cần khoảng 20–25 giờ (`ROADMAP.md` mục 3) | Lab có GPU cho seed 3 / IEMOCAP chạy lại không |

## 4. Đối chiếu với chuẩn một bài hội nghị

| Tiêu chí | Hiện có | Đánh giá |
|---|---|---|
| Mốc (baseline) mạnh | T (LLM chỉ lời) 35,84; logistic trên đặc trưng giọng **37,6** (5 đặc trưng) / **38,7** (9 đặc trưng), ngoài LLM (`results/P2/runs_r3/TPV_s7/build_report.txt`); IEMOCAP của Thực | ❌ **Thiếu mô hình âm thanh (SSL) và mô hình chữ (PhoBERT)**. Đáng lo: logistic trên 9 con số giọng **hơn** LLM chỉ lời (38,7 so với 35,8) và ngang TV (35,6). Reviewer sẽ hỏi "LLM thêm được gì?" |
| Đối chứng (ablation) | T / TP / TPs (tráo mô tả), TPI3, TPI2, TPinit, TPvi, TV, TPV, TPsp, TPqwen | ✅ Rất đầy đủ, có quy tắc khoá trước |
| Nhiều seed | 2 seed cho mọi hàng | ⚠️ Tối thiểu. Từng seed lệch tới khoảng ±1,7 điểm; seed 42 từng thổi phồng tới +3 điểm (lượt 2) |
| Kiểm định | CI bootstrap theo nhóm, bản bỏ speaker 0, quy tắc khoá trước, không hiệu chỉnh đa so sánh (đã ghi rõ số phép so) | ✅ Tốt hơn mặt bằng chung. Nên thêm: bootstrap theo người nói lồng seed, hoặc kiểm định hoán vị |
| So với IEMOCAP / đề tài 2 | Hai bộ số, so cùng cách tính | ⚠️ Khác thiết lập: 5 so với 4 lớp, có/không ngữ cảnh hội thoại, A100 so với T4 4-bit. **Bài phải ghi rõ dùng bộ (a) hay (b)**; đề xuất dùng (b) "WF1 gộp" vì cùng cách tính với số ViSEC gộp |
| Tái lập | Code, notebook, PREREG, adapter đẩy lên HF private (18 run) | ✅ |
| Mức tuyệt đối | macro-F1 cao nhất 46,0 (TPsp) | ⚠️ Thấp; phải đặt cạnh số đã công bố trên ViSEC (chưa có trong repo, cần đọc bài ICASSP 2024) |

## 5. Lỗ hổng và mối đe dọa tới tính đúng đắn

| Mối đe dọa | Kiểm được gì | Mức | Cách xử lý |
|---|---|---|---|
| **Rò rỉ fold** | Kiểm 09/12 trên `results/visec_v0_v2/v1_folds.csv`: 147 người nói và 145 nhóm, **không ai nằm ở hơn 1 fold**; audio trùng đã gộp nhóm, giữ 1 bản (`docs/vietnamese/01_VISEC_7_DIEM_VA_TRIEN_KHAI.md`) | Thấp | Ghi trong bài |
| Rò rỉ nhẹ không dùng nhãn | Chuẩn hoá z theo người nói dùng cả câu test của chính người đó; ngưỡng 5 mức lấy phân vị trên toàn bộ dữ liệu (không dùng nhãn) (`src/layers/l1_build_inputs.py`) | Thấp | Ghi là "transductive, không dùng nhãn"; nếu reviewer hỏi thì tính lại ngưỡng chỉ trên train |
| **Speaker 0 chiếm 44%** (fold 0 = 2.217 câu, nghiêng về angry: 855 câu) | Mọi số đều có bản bỏ speaker 0 | **Cao** | Báo cả hai bản; đặt "phụ thuộc người nói" thành một phát hiện |
| Phân phối nhãn | neutral 1.505 · angry 1.465 · sad 1.056 · happy 973 (`v1_folds.csv`); mô hình thiên về neutral (TV đoán neutral 56–68%) | Vừa | Macro-F1 làm số chính (đã làm); báo ma trận nhầm |
| Nhiễu seed | ±1,7 điểm; 2 seed | Vừa | Seed thứ 3 cho các hàng chính (T, TP, TPvi, TPsp, TPspvi) nếu còn quota |
| Lời từ ASR (PhoWhisper), không có lời chuẩn | 4.917/4.999 lời khác nhau | Vừa | Ghi là hạn chế; lỗi ASR có thể mang theo tín hiệu giọng |
| Chọn sau khi xem số | TPsp là hàng cao nhất nhưng P3-e chỉ quy định "sửa lệch", hiệu macro chỉ để mô tả; Qwen đọc bằng greedy dựng lại (quyết sau khi xem số) | Vừa | Ghi rõ trong bài; TPspvi phải có PREREG_P4 trước khi chạy |
| Siêu tham số | Giữ đúng công thức Thực (lr 2e-4, 1 epoch, r16), không dò | Thấp (công bằng) | Ghi là "không dò siêu tham số" |
| Khác thiết lập khi so IEMOCAP | xem mục 4 | Vừa | Ghi rõ; chạy lại IEMOCAP bằng QLoRA nếu Thực đồng ý |
| Giải mã | LLaMA tách `sad` thành `>s`; Qwen có phạt lặp mặc định | Đã xử lý | Biến thành đóng góp C4 |

## 6. Điểm mạnh / điểm yếu (tóm tắt)

**Mạnh:**
1. Góc nhìn mới: thanh điệu × mô tả giọng × LLM.
2. G2 là phát hiện đặc thù tiếng Việt.
3. Quy trình chặt: PREREG cho mọi đợt, 2 seed, CI theo nhóm, bản bỏ speaker 0, ghi cả kết quả âm.
4. Hai cải tiến vững (TPvi +2,61, TPsp +4,15) và chẩn đoán có cơ chế (layer + giải mã).

**Yếu:**
1. Thiếu mốc mạnh ngoài LLM. Logistic 9 con số giọng đã hơn LLM chỉ lời.
2. Hiệu ứng giọng phụ thuộc speaker 0 và mô hình nền.
3. Cải tiến tốt nhất không đặc thù giọng (lợi chủ yếu do hiểu hướng dẫn và giải mã).
4. Mức tuyệt đối thấp; một bộ dữ liệu; 2 seed.

## 7. Để "đạt rồi vượt" (chi tiết ở `ROADMAP.md`, `PIPELINE.md`)

1. **Mốc mạnh:** SSL âm thanh (wav2vec2-XLS-R / emotion2vec), PhoBERT trên lời ASR, ghép muộn LLM + logistic giọng (chạy được bằng CPU vì đã có điểm). → trả lời "LLM thêm được gì".
2. **Hàng tốt nhất có đăng ký trước:** TPspvi (PREREG_P4), 2 seed.
3. **Seed 3** cho các hàng chính nếu còn quota.
4. Viết theo khung phân tích, đặt C2 + C4 + C3 lên đầu.
