# Chẩn đoán lỗi: mô hình sai ở đâu, và vì sao (09/12/2026)

**Không dùng GPU.** Chỉ dùng preds/điểm đã có của 18 run (2 seed) + `prosody.csv`, ASR. Script: `src/analysis/diagnose_p4.py`. Mọi bảng, hình: `results/DIAG/` (`report.txt` là log đầy đủ). Số chính như mọi nơi khác: macro-F1 greedy, gộp 4.999 câu, gộp 2 seed bằng trung bình xác suất (đúng như `aggregate.py`, PREREG_P2 mục "Hạt giống"); CI 95% bootstrap theo `group`.

**Ngưỡng bộ lọc được khoá trước khi chạy:** `docs/layers/NGUONG_LOC_P4_2026-12-09.md` (18:53). Các mục 6–7 dưới đây là **đối chứng thêm sau khi xem số**, chỉ để giải thích, không dùng để đổi quyết định đã khoá.

## 0. Kết luận trong 6 dòng

1. **Lỗi lớn nhất là dồn về "neutral":** 49–57% câu vui và câu buồn bị đoán là trung tính, ở mọi cấu hình (hình `fig_confusion.png`). Giọng chỉ sửa được lớp **giận** (đoán đúng 42% → 63%).
2. **Khoảng 1/2 số câu có cảm xúc (1.736 câu) có lời "trông trung tính"**: mô hình chỉ đọc lời (T) đoán neutral. TP chỉ cứu được 24% số đó.
3. **Phần lớn khác biệt giữa các cấu hình là lệch giải mã, không phải thông tin.** Sau khi hiệu chỉnh 4 điểm nhãn trên tập val (một LR rất nhỏ), mọi cấu hình có giọng hội tụ về khoảng 45–47. TPvi − TP còn +0,55 (CI chứa 0), TPsp − TP còn 0,00. Chỉ có **Qwen2.5 còn hơn TP: +1,27 [+0,44; +3,02]**.
4. **Lợi của giọng là thật và vững hơn mình tưởng:** sau hiệu chỉnh, TP − T = **+6,76 [+2,75; +8,44]**, bỏ speaker 0 **+4,29** (greedy chỉ +2,34). Với Qwen: +5,45, bỏ speaker 0 +3,48.
5. **9 đặc trưng câu đã được dùng hết:** ghép thêm chúng ngoài LLM vào TP / TPvi / TPsp đã hiệu chỉnh: khoảng 0. Các cách viết lại cùng 9 con số (mịn hơn, trừ thanh, vector) đều không đổi kết quả sau hiệu chỉnh.
6. → Muốn tốt hơn thì phải **thêm thông tin giọng mới** (embedding âm thanh SSL), không phải viết lại mô tả. Mô hình nền mạnh hơn (Qwen) là đòn bẩy thứ hai.

## 1. Ma trận nhầm và F1 từng lớp

Nguồn: `results/DIAG/per_class_f1.csv`, `cm_*.csv`, `fig_confusion.png`, `fig_per_class.png`. Phân bố nhãn vàng: vui 19,5% · buồn 21,1% · trung tính 30,1% · giận 29,3%.

| Cấu hình | macro-F1 | F1 vui | F1 buồn | F1 trung tính | F1 giận | % đoán trung tính |
|---|---|---|---|---|---|---|
| T | 35,84 | 35,0 | 24,4 | 41,5 | 42,5 | 51,7 |
| TP | 41,87 | 34,3 | 24,3 | 48,9 | 60,0 | 50,1 |
| TPvi | 44,48 | 35,5 | 31,5 | 50,4 | 60,6 | 47,7 |
| TV | 35,62 | 23,3 | 13,9 | 49,4 | 55,9 | 65,1 |
| TPV | 39,08 | 24,9 | 21,9 | 48,8 | 60,7 | 53,5 |
| TPsp | 46,01 | 35,5 | **41,0** | 48,0 | 59,6 | 40,7 |
| TPqwen | 43,82 | 34,4 | 31,8 | 48,6 | 60,6 | 47,3 |

- Lớp **vui** kém nhất và **không cấu hình nào cải thiện được** (F1 khoảng 34–36; ma trận nhầm: 44–51% câu vui bị đoán trung tính).
- Lớp **buồn** bị kéo xuống vì cách giải mã (`>s`, xem KET_QUA_P2 mục 5): TPsp sửa được (24 → 41).
- Lớp **giận** là chỗ giọng giúp nhiều nhất (42 → 60). Các đặc trưng câu (cao độ, cường độ, tốc độ) chủ yếu mang **mức kích thích (arousal)**, ít mang **tích cực/tiêu cực (valence)**: vui và buồn khó tách khỏi trung tính.

## 2. Câu nào được sửa, câu nào bị làm hỏng (so với T)

Nguồn: `results/DIAG/fix_break_vs_T.csv`, `text_neutral_subset.csv`.

| Cấu hình | sửa đúng | làm hỏng | ròng | sửa theo lớp (vui / buồn / trung tính / giận) | hỏng theo lớp |
|---|---|---|---|---|---|
| TP | 776 | 362 | +414 | 52 / 36 / 286 / 402 | 67 / 39 / 154 / 102 |
| TPvi | 870 | 375 | +495 | 79 / 87 / 305 / 399 | 75 / 26 / 173 / 101 |
| TPV | 850 | 481 | +369 | 23 / 40 / 338 / 449 | 142 / 62 / 165 / 112 |
| TPsp | 918 | 434 | +484 | 69 / **223** / 247 / 379 | 66 / 9 / 246 / 113 |
| TV | 732 | 479 | +253 | 23 / 14 / 396 / 299 | 157 / 96 / 67 / 159 |

- TP sửa chủ yếu **giận** (402) và **trung tính** (286); với vui và buồn, số sửa ≈ số hỏng.
- Câu được sửa có giọng "nổi" hơn một chút (độ nổi trung bình 0,96 so với 0,93 khi làm hỏng; toàn bộ 0,92) và ngắn hơn (8,2 so với 8,7 âm tiết).
- **Tập "lời trung tính nhưng có cảm xúc"** (T đoán neutral, nhãn thật khác neutral): **1.736 câu = 34,7% toàn bộ = 49,7% số câu có cảm xúc.** Trên tập này TP đúng 23,7%, TPvi 27,5%, TPsp 32,3%, TV 14,9%; 51–81% vẫn bị đoán trung tính. Đây là chỗ thông tin giọng phải gánh, và cũng là khoảng trống lớn nhất.

## 3. Theo nhóm câu: độ dài, ASR, độ nổi của giọng, speaker 0

Nguồn: `results/DIAG/by_group.csv`. **WER không tính được** vì ViSEC không có lời chuẩn. Dùng 2 đại lượng thay thế: (a) "ASR ảo giác" = lời thô khác lời đã làm sạch (bỏ đuôi lặp / `unk`); (b) "ASR lệch khi làm phẳng F0" = khoảng cách sửa từ giữa lời ASR của audio gốc và audio đã làm phẳng F0 (> 0,3 = lời phụ thuộc mạnh vào cao độ).

| Nhóm | n | T | TP | TPvi | TPsp | TP − T |
|---|---|---|---|---|---|---|
| ≤ 5 âm tiết | 1.379 | 28,4 | 35,9 | 38,4 | 38,8 | +7,5 |
| 6–10 âm tiết | 2.438 | 37,0 | 42,8 | 46,5 | 47,9 | +5,9 |
| > 10 âm tiết | 1.182 | 41,1 | 45,6 | 46,2 | 48,6 | +4,5 |
| ASR ảo giác | 1.748 | 33,2 | 38,5 | 42,4 | 42,6 | +5,3 |
| ASR sạch | 3.251 | 37,1 | 43,5 | 45,4 | 47,7 | +6,4 |
| giọng nổi (1/3 trên) | 1.665 | 33,0 | 39,1 | 44,1 | 43,8 | +6,1 |
| giọng phẳng (1/3 dưới) | 1.665 | 37,7 | 43,5 | 44,7 | 48,0 | +5,8 |
| speaker 0 | 2.217 | 31,4 | 41,3 | 46,1 | 47,9 | **+9,9** |
| bỏ speaker 0 | 2.782 | 38,9 | 41,3 | 42,6 | 43,9 | +2,3 |

- Câu **ngắn** khó nhất (lời ít thông tin), và giọng giúp nhiều hơn ở câu ngắn (+7,5).
- **ASR ảo giác** làm mọi cấu hình kém khoảng 4–5 điểm, nhưng lợi của giọng gần như như nhau → ASR không phải nút thắt chính của phần giọng. Hướng "bền với ASR" có trần thấp.
- **Speaker 0** gánh phần lớn lợi theo greedy (+9,9 so với +2,3).

## 4. L3: thông tin giọng nằm ở đâu, bị bỏ qua hay bị hiểu sai?

Nguồn: `results/L3/{TP,TPvi}/l3_probe_table.csv`, `l3_contrasts.csv`; `docs/layers/KET_QUA_L1_2026-12-04.md`.
- **Có trong biểu diễn, không mất ở tầng cuối:** probe TP − TPs dương từ L12 trở đi, ở L32: +3,81 (đã train) và +3,47 (chưa train).
- **Không bị bỏ qua:** đầu ra LLM tụt 12 điểm khi tráo mô tả (TP − TPs +12,11; `results/P2/agg_final_2seed_greedy/`). **Không bị hiểu sai:** mô tả đúng giúp, mô tả tráo làm hại.
- **Mất ở bước giải mã:** khi zero-shot (L1), probe hơn đầu ra +6,16. Sau train, chính đầu ra đã hiệu chỉnh (46,25) lại hơn probe L32 (39,4; probe chỉ học trên 1 fold, 4.096 chiều). Tức sau train thông tin đã tới được đầu ra; phần mất còn lại là **lệch về trung tính khi giải mã**, và một LR 4 chiều lấy lại được (mục 6–7).

## 5. Độ ổn định: phần nào là nhiễu, phần nào là hiệu thật

Nguồn: `results/DIAG/stability_summary.csv`, `by_fold_seed.csv`, `ensemble_vs_single.csv`.

| Cấu hình | 2 seed đoán giống nhau | lệch seed trung bình mỗi fold | lệch seed gộp | lợi khi gộp 2 seed |
|---|---|---|---|---|
| T | 73,0% | 2,89 | 0,53 | +0,27 |
| TP | 73,9% | 2,46 | 0,36 | +0,90 |
| TPvi | 80,4% | 2,28 | **3,28** | +1,07 |
| TPsp | 79,7% | 3,12 | 2,16 | +0,68 |
| TV | 73,2% | 5,57 | 2,72 | −0,09 |
| TPqwen | 84,6% | 2,23 | 1,49 | +0,06 |

- **Hai seed chỉ đoán giống nhau 73–85% số câu.** Ở mức từng fold, hai seed lệch 2–3,5 điểm (TV 5,6).
- **Mọi số "2 seed" là của ensemble 2 mô hình** (trung bình xác suất), nên cao hơn trung bình mô hình đơn tới +1,1 (TPvi). Bài phải ghi rõ. Hiệu nhỏ hơn khoảng 2 điểm giữa hai cấu hình, nếu chỉ có 1 seed, là nằm trong nhiễu.
- **Hiệu thật** (vững qua seed, fold, bỏ speaker 0, và cả sau hiệu chỉnh): chỉ có **giọng so với không giọng** (+6,76; bỏ speaker 0 +4,29) và (yếu hơn) **Qwen so với LLaMA** (+1,27).

## 6. Bộ lọc rẻ (ngưỡng khoá trước) + đối chứng

Nguồn: `results/DIAG/cheap_filter.csv`, `controls_calibration_vs_fusion.csv`.

**Theo ngưỡng đã khoá** ("qua" = hiệu ≥ ngưỡng, CI > 0, bỏ speaker 0 > 0):

| Mã | Phép thử | Hiệu [CI 95%] | Bỏ speaker 0 | Qua? |
|---|---|---|---|---|
| F-a | ghép muộn T + 9 z, so với T | +9,12 [+5,02; +11,00] | +7,25 | qua |
| F-a | ghép muộn TPvi + 9 z, so với TPvi | +2,14 [+0,82; +5,61] | +3,69 | qua |
| F-a | ghép muộn TPsp + 9 z, so với TPsp | +0,63 [−0,66; +3,80] | +2,08 | **không** |
| F-b | bias lớp TP (dò trên val) | +3,28 [+2,13; +6,07] | +4,49 | qua |
| F-b | bias lớp TPvi / TPsp | +0,87 / −3,25 | | **không** |
| F-c | trung bình TPvi + TPsp, so với TPsp | +0,31 [−0,34; +1,14] | +0,52 | **không** |
| F-d | LR chỉ 9 z: 37,83 (so với T +1,99; so với TP −4,03) | mô tả | | — |

**Đối chứng (sau khi xem số): tách "hiệu chỉnh" khỏi "thêm giọng".** Hiệu chỉnh = LR chỉ trên 4 log-xác suất nhãn của LLM, học trên val.

| Phép so | Hiệu [CI 95%] | Bỏ speaker 0 | Đọc |
|---|---|---|---|
| T hiệu chỉnh − T | +3,65 [−0,31; +5,47] | +1,42 | |
| T ghép muộn + 9 z − T hiệu chỉnh | **+5,47 [+4,15; +7,77]** | +5,83 | giọng ngoài LLM giúp mô hình chỉ lời |
| TP hiệu chỉnh − TP | **+4,39 [+1,64; +5,84]** | +3,38 | lệch giải mã của TP rất lớn |
| TP ghép muộn + 9 z − TP hiệu chỉnh | +0,03 [−1,27; +3,09] | +1,83 | **9 đặc trưng đã được TP dùng hết** |
| T ghép muộn + 9 z − TP hiệu chỉnh | −1,29 [−3,27; +3,29] | +1,54 | ghép muộn ≈ LLM đọc mô tả (không hơn) |
| TPsp ghép muộn + 9 z − TPsp hiệu chỉnh | +0,39 [−0,82; +3,21] | +1,88 | như trên |

→ Cái "qua" của F-a và F-b **chủ yếu là hiệu chỉnh lệch lớp**, không phải thêm thông tin. Khi so công bằng (cả hai bên đều hiệu chỉnh), ghép muộn 9 đặc trưng **không** hơn cho LLM đọc mô tả. Vì vậy F-a **không** được đưa vào PREREG_P4 như một phương pháp; còn hiệu chỉnh được đưa vào như **cách đánh giá** (xem mục 7).

## 7. Đọc lại mọi cấu hình sau hiệu chỉnh (đối chứng, sau khi xem số)

Nguồn: `results/DIAG/recalibrated_all.csv`, `recalibrated_table.csv`, `fig_greedy_vs_calibrated.png`.

| Cấu hình | greedy | sau hiệu chỉnh | − TP (hiệu chỉnh) [CI] | bỏ speaker 0 |
|---|---|---|---|---|
| T | 35,84 | 39,49 | −6,76 [−8,44; −2,75] | −4,29 |
| TP | 41,87 | **46,25** | — | — |
| TPI3 | 42,24 | 46,08 | −0,18 [−0,82; +1,52] | +0,66 |
| TPI2 | 42,13 | 44,82 | −1,44 [−2,59; +1,00] | +0,20 |
| TPinit | 42,69 | 46,35 | +0,10 [−0,47; +1,43] | +0,61 |
| TPvi | 44,48 | 46,80 | **+0,55 [−0,35; +1,33]** | +0,47 |
| TV | 35,62 | 45,85 | −0,40 [−2,62; +0,51] | −1,34 |
| TPV | 39,08 | 44,65 | −1,60 [−3,28; −0,57] | −1,98 |
| TPsp | 46,01 | 46,26 | **0,00 [−1,32; +0,61]** | −0,52 |
| **TPqwen** | 43,82 | **47,52** | **+1,27 [+0,44; +3,02]** | +1,92 |

Phần giọng trong cùng mô hình, sau hiệu chỉnh:

| Phép so | Hiệu [CI 95%] | Bỏ speaker 0 |
|---|---|---|
| TP − T | +6,76 [+2,75; +8,44] | +4,29 [+2,14; +6,26] |
| TPvi − TPvi:T | +7,52 [+4,26; +8,86] | +5,81 |
| TPsp − TPsp:T | +6,56 [+2,91; +8,07] | +4,50 |
| TPqwen − TPqwen:T | +5,45 [+1,92; +6,83] | +3,48 |

**Hệ quả (trung thực):**
- Lợi của **prompt tiếng Việt** (+2,61) và **nhãn có dấu cách** (+4,15) theo greedy gần như toàn bộ là **sửa lệch giải mã**. Khi đã hiệu chỉnh thì chúng không khác TP. Riêng "chỉ lời + hướng dẫn tiếng Việt +5,71" cũng là lệch giải mã: TPvi:T sau hiệu chỉnh 39,28 so với T 39,49.
- **Vector giọng không còn "kém hơn chữ"** sau hiệu chỉnh (TV ≈ TP, −0,40). Phần "kém" theo greedy là do TV đoán trung tính 65%.
- **Giọng giúp thật, vững, không chỉ nhờ speaker 0**: +4,3 đến +5,8 khi bỏ speaker 0, cho cả LLaMA và Qwen.
- **Trần hiện tại** với 9 đặc trưng câu: khoảng 46–47,5. Thứ duy nhất còn đẩy được là **mô hình nền** (Qwen +1,27).
- Các kết luận đã khoá trong PREREG_P2/P2B/P3 vẫn giữ nguyên **theo greedy**, vì đó là quy tắc đã đăng ký. Phần hiệu chỉnh là phân tích thêm, phải ghi rõ trong bài.

## 8. Hạn chế của chính bản chẩn đoán này
- Hiệu chỉnh học trên ~700 câu val mỗi fold (fold 4 học trên fold 0 = speaker 0); số có thể lạc quan nhẹ vì trong bài so sánh nhiều cách trên cùng val/test. Nhưng nó chỉ có 20 tham số (LR 4 → 4) và **cùng một cách** cho mọi cấu hình.
- Không có lời chuẩn nên không đo được WER thật.
- Các mục 6–7 đặt ra sau khi xem số bộ lọc. Đã ghi rõ; không đổi ngưỡng đã khoá.

## 9. Giả thuyết cải tiến (truy về từng phát hiện)

| # | Hướng | Giả thuyết + cơ chế | Bằng chứng ủng hộ | Bằng chứng chống | Chi phí | Rủi ro | Phép thử rẻ → kết quả |
|---|---|---|---|---|---|---|---|
| **A** | **Embedding âm thanh SSL, ghép muộn với LLM đã hiệu chỉnh** | 9 đặc trưng câu chỉ mang mức kích thích; embedding SSL mang thêm âm sắc/phổ → tách vui/buồn khỏi trung tính | mục 6 (9 đặc trưng đã dùng hết), mục 1 (lỗi vui/buồn → trung tính), mục 2 (1/2 câu cảm xúc có lời trung tính), mục 7 (giọng giúp thật) | dữ liệu nhỏ (2–3,6 nghìn câu train); SSL đa ngôn ngữ không tinh chỉnh cho cảm xúc tiếng Việt; số SSL đã công bố trên ViSEC **cần kiểm** (bài ICASSP 2024, ViP-VL arXiv 2606.10360) | khoảng 1 giờ GPU + CPU | SSL một mình mạnh hơn LLM → bài phải định vị lại | F-e (cần GPU) → **chưa chạy**, đăng ký ở PREREG_P4 |
| **B** | **Mô hình nền mạnh tiếng Việt hơn (Qwen2.5) + hiệu chỉnh** | LLM hiểu lời tốt hơn → bớt lỗi lời "trông trung tính" | mục 7: TPqwen +1,27 [+0,44; +3,02] so với TP sau hiệu chỉnh; giọng trong Qwen vẫn +5,45 | lợi nhỏ; chỉ 1 mô hình nền khác | 0 (đã có preds) | — | **đã có số** → dùng làm mốc chính của P4 |
| **C** | **Đánh giá sau hiệu chỉnh** (cách đo, không phải phương pháp) | so sánh greedy lẫn lệch giải mã với thông tin | mục 6–7: TP +4,39 khi hiệu chỉnh; khác biệt TPvi/TPsp/TV biến mất | hiệu chỉnh cần nhãn val (chuẩn trong học máy, nhưng phải ghi rõ) | 0 | reviewer có thể coi là "mẹo" | F-b (TP) **qua**; đưa vào PREREG_P4 như cách đo |
| D | Viết lại mô tả giọng bằng tiếng Việt tự nhiên / tương đối theo người nói / có so sánh | LLM hiểu mô tả tốt hơn | (greedy) TPvi +2,61 | **chống mạnh:** sau hiệu chỉnh TPvi ≈ TP (+0,55); TPI2, TPI3, TV ≈ TP; z đã tương đối theo người nói; 5 mức so với z ngoài LLM 37,2 so với 37,6 | 6 giờ GPU | tốn GPU cho hiệu 0 | **bác bỏ** (không cần GPU) |
| E | Cân bằng lớp / ngưỡng theo lớp | sửa dồn về trung tính | mục 1 | đã được C làm với 20 tham số | 0 | — | gộp vào C |
| F | Bền với ASR (train trên lời nhiễu) | lỗi ASR làm hỏng lời | ASR ảo giác kém 4–5 điểm (mục 3) | lợi của giọng như nhau; không có lời chuẩn để đo | GPU | — | **không ưu tiên** |
| G | Gộp nhiều seed / nhiều mô hình | giảm nhiễu | gộp 2 seed +0,3 đến +1,1 (mục 5) | không phải đóng góp mới; TPvi + TPsp chỉ +0,31 (F-c không qua) | 0 | — | giữ như thực hành, không đưa vào bài như phương pháp |

**Xếp hạng theo lợi kỳ vọng / chi phí:** A (lợi có thể lớn, khoảng 1 giờ GPU) > B (đã có, dùng ngay) > C (miễn phí, bắt buộc cho tính đúng) ≫ D, F (bác bỏ / không ưu tiên). Đường lối mới: `docs/DUONG_LOI_MOI_2026-12-09.md`.
