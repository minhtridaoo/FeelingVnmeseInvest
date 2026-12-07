# Định hướng paper — đánh giá pipeline hiện tại và kế hoạch tiếp (05/12/2026)

**Trạng thái:** `PROPOSED` (Claude đề xuất, Trí và cô chưa duyệt).

**Nguồn:**
- thư mục Drive `NCKH]` Thực share (đọc qua `H:\.shortcut-targets-by-id\...`);
- Kaggle API;
- repo này;
- một phép đo mới trên `results/visec_v0_v2/v1_syllables.parquet` (mục 3).

## 0. Trả lời nhanh

- **L1 đã chạy xong:** notebook `ojanek/l1-layers-visec-kaggle` COMPLETE ngày 04/12. Kết quả ở `results/L1/` và `docs/layers/KET_QUA_L1_2026-12-04.md`.
- **P0 và I3: đã xong (05/12 tối)**. Kết quả ở `docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md`; định hướng Scopus ở **mục 8**.

## 1. Thực gửi gì (thư mục `NCKH]`)

| Mục | Nội dung |
|---|---|
| `Text-Only-SFT/` (R1) | LoRA r16 trên LLaMA-3-8B-Instruct, 5 fold, chỉ lời |
| `SpeechCueLLM/` (R2) | Như trên, thêm 1 dòng mô tả giọng mức câu (5 mức pitch/volume/rate). **Adapter fold_5 chính là cái dùng trong L1** |
| `VowelPrompt/` (R3) | Mô tả giọng **theo từng nguyên âm**: pitch, độ dốc pitch, volume, độ dài; căn chỉnh bằng MFA |
| `InstructERC/` (B1) | Khuôn InstructERC kèm 1 câu minh hoạ truy hồi bằng SBERT |
| `_fold_data/` | Đặc trưng câu (`utt_norm`) và nguyên âm (`vowels_norm`, 142k nguyên âm) đã chuẩn hoá theo từng fold; câu minh hoạ IERC |
| `iemocap/` | `IEMOCAP_full_release.tar.gz` (17,7 GB) và `emoeval.zip` (chỉ có nhãn EmoEvaluation, **không có lời**) |

- **Thiết lập:** IEMOCAP 5 nhãn; mỗi fold test 1 session, val 1 session, train 3 session; 1 epoch; lr 2e-4; batch hiệu dụng 16; seed 42; chạy trên A100 80GB ngày 28/11 (khoảng 13–40 phút mỗi fold).
- **Mỗi fold có:** `metrics.json`, `preds_test.csv` (uttid, gold, pred), `train_log.csv`, `sample_prompt.json`.

**Kết quả trên IEMOCAP (WF1, trung bình 5 fold ± độ lệch chuẩn):**

| Phương pháp | WF1 | Hơn chỉ lời |
|---|---|---|
| Text-Only-SFT | 75,87 ± 3,91 | — |
| InstructERC | 76,88 ± 3,77 | +1,01 |
| SpeechCueLLM | 77,38 ± 3,88 | **+1,51** (theo từng fold: +0,5; +1,0; +1,1; +2,8; +2,1, đều dương) |
| VowelPrompt | 77,67 ± 3,03 | **+1,80** (từng fold: +1,6; −0,1; +1,7; +4,6; +1,1) |

**Ý nghĩa:** ở tiếng Anh, khi đã train, mô tả giọng giúp khoảng 1,5–1,8 điểm WF1, và mô tả mịn theo nguyên âm giúp nhiều nhất. Đây là **mốc tiếng Anh** để so với tiếng Việt, và chạy cùng một công thức train.

## 2. Pipeline hiện tại có ra được một paper hội nghị không?

**Kết luận thẳng: chưa.** Pipeline hiện tại (V0–V2 → L1 → P0 → I1/I3 → LoRA ít) mới cho được **phần phân tích** của một paper, chưa cho được **kết quả chính**. Lý do: mọi số trên tiếng Việt đến giờ đều là **zero-shot** từ một adapter train trên IEMOCAP tiếng Anh.

| Reviewer sẽ hỏi | Hiện trạng | Mức nghiêm trọng |
|---|---|---|
| "Sao không train trên tiếng Việt?" Zero-shot từ adapter tiếng Anh không phải thiết lập thực tế | Chưa có bảng train trên ViSEC | **Cao**: thiếu bảng chính |
| Hiệu giọng có thật không? | +3 điểm (probe), 1 adapter, 1 seed; P0d đang chạy lại | Cao |
| Phương pháp mới là gì? | I1/I3 mới là sửa đầu vào zero-shot; chưa có so sánh có train | Cao |
| Khác gì pitch-fusion trên ViSEC (ICASSP 2024) và arXiv 2604.01711? | Chưa định vị rõ | Vừa |
| G2 "làm phẳng F0 thì hỏng thanh" là điều hiển nhiên? | Đúng là dễ đoán. Giá trị nằm ở chỗ nó làm hỏng *phép đo đóng góp của giọng* | Vừa: chỉ nên là động cơ, không phải đóng góp chính |
| Dữ liệu | 1 bộ; speaker 0 = 44% và = toàn bộ fold 0; lời là ASR | Vừa: ghi rõ ở hạn chế, có phân tích bỏ speaker 0 |
| Căn chỉnh âm tiết | Dùng mốc thời gian PhoWhisper, **mục 3 cho thấy có vấn đề** | **Cao** cho I3 và mọi phương pháp mức âm tiết |

**Điểm mạnh nên giữ:**
- câu hỏi rõ (thanh điệu × mô tả giọng × LLM);
- quy tắc khoá trước (PREREG);
- có probe theo layer;
- có mốc tiếng Anh cùng công thức (của Thực);
- G2 là động cơ tốt.

## 3. Phát hiện mới hôm nay: căn chỉnh âm tiết bằng PhoWhisper không đáng tin

Trên 35.996 âm tiết (4.937 câu) của V1, mình lấy độ dốc F0 trong âm tiết (5 điểm) và tính R² cross-fit theo 5 fold:

| Đại lượng | R²(thanh) | R²(thanh × vùng) | R²(cảm xúc) |
|---|---|---|---|
| độ dốc F0 | **0,007** | 0,020 | −0,001 |
| F0 trung bình (so với trung vị người nói) | 0,075 | 0,097 | 0,069 |

- Trung bình độ dốc của thanh **sắc** là 0,02. Thanh sắc đáng lẽ phải đi lên rõ.
- Ở tiếng Việt, thanh quyết định hình dạng đường F0 của âm tiết. R² ≈ 0 gần như chắc chắn là do **mốc thời gian từ PhoWhisper không khớp với âm tiết thật**, chứ không phải thanh không ảnh hưởng đến pitch.
- **Hệ quả:**
  - I3 dùng cùng mốc thời gian này. Nếu I3 âm tính thì **không** được kết luận "trừ khuôn thanh vô ích"; chỉ được nói "với căn chỉnh hiện tại".
  - Ghi chú này viết **trước khi** có kết quả I3. Quy tắc trong PREREG_I3 không đổi.
  - G1 (không đạt) cũng có thể một phần do nhiễu căn chỉnh.
  - Mọi phương pháp mức âm tiết (VowelPrompt tiếng Việt, I3) cần **căn chỉnh cưỡng bức (MFA tiếng Việt)** trước.

## 4. Đề xuất khung paper (định hướng lại)

**Tên tạm:** *Tone or Emotion? Prosody Descriptions for LLM-based Speech Emotion Recognition in a Tonal Language*

**Câu hỏi nghiên cứu:**
- **RQ1:** Khi đã train, mô tả giọng giúp LLM nhận diện cảm xúc tiếng Việt nhiều như tiếng Anh không? (ViSEC so với IEMOCAP, cùng công thức của Thực)
- **RQ2:** Ở tiếng Việt, pitch trong mô tả bị thanh điệu chiếm bao nhiêu? Mô tả **đã trừ thanh** (mức câu: I3; mức âm tiết: VowelPrompt đã trừ thanh) có giúp hơn không?
- **RQ3 (phân tích):** Thông tin giọng nằm ở đâu trong LLM, và nút thắt ở đâu? Gồm L1, P0, chạy trên cả hai ngôn ngữ.

**Đóng góp dự kiến:**
1. **Benchmark đầu tiên** cho mô tả giọng + LLM trên tiếng Việt: Text-SFT, SpeechCue, VowelPrompt (theo âm tiết), InstructERC trên ViSEC, 5 fold độc lập người nói. Đặt cạnh IEMOCAP.
2. **Phương pháp:** mô tả giọng đã trừ thanh (tone-normalized), ở mức câu và mức âm tiết.
3. **Phân tích:** chẩn đoán G2 (thao tác pitch trộn lẫn thanh và cảm xúc) + probe theo layer (L1/P0) cho cả hai ngôn ngữ.

**Bảng chính (cần có):**

| | IEMOCAP (của Thực) | ViSEC (cần làm) |
|---|---|---|
| Text-SFT | 75,87 | ? |
| SpeechCue | 77,38 | ? |
| VowelPrompt / theo âm tiết | 77,67 | ? |
| InstructERC | 76,88 | ? |
| **SpeechCue đã trừ thanh** (ours) | (tiếng Anh: không áp dụng) | ? |
| **Theo âm tiết, đã trừ thanh** (ours) | — | ? |

- **Độ đo:** WF1 (giống Thực) và macro-F1.
- **Đóng góp của giọng sau khi train:** TP − T và TP − TPs (lúc test thay mô tả bằng mô tả của câu khác).
- **Độ tin cậy:** CI bootstrap theo nhóm; ≥ 2 seed; báo cả bản bỏ speaker 0.

**Phương án lùi** (nếu bản đã trừ thanh không hơn): paper thành *benchmark + phân tích*. Nội dung: "mô tả giọng giúp tiếng Anh, giúp ít (hoặc không giúp) tiếng Việt, và đây là lý do (thanh điệu chen vào pitch, nút thắt ở mô tả)". Vẫn đủ cho Interspeech hoặc hội nghị khu vực, nếu phân tích chặt.

**Nơi nộp có thể:** Interspeech 2027; ACL Rolling Review (ACL/EMNLP Findings); các hội nghị khu vực và tiếng Việt (VLSP workshop, RIVF, KSE, PACLIC, O-COCOSDA). **Hạn nộp phải tra trên trang chính thức**, không dùng ước đoán. Chốt nơi nộp cùng cô.

## 5. Kế hoạch triển khai

| Giai đoạn | Việc | Ra cái gì | Điểm quyết định |
|---|---|---|---|
| **A. Khép phần zero-shot** (đang làm) | Đọc P0 (P0d + I1) và I3 theo PREREG | `KET_QUA_P0`, `KET_QUA_I3` | Khuôn đầu vào nào đáng mang sang phần train |
| **A2. Căn chỉnh** (mới, làm ngay) | MFA tiếng Việt trên khoảng 200 câu ViSEC; tính lại R²(thanh) của độ dốc F0. Viết PREREG ngắn trước | `docs/layers/PREREG_ALIGN.md` + kết quả | R²(thanh) tăng rõ → chạy MFA toàn bộ và tính lại đặc trưng âm tiết, I3 (I3-MFA). Không tăng → xem lại cách lấy F0 |
| **B. Mốc train trên ViSEC** | Chuyển công thức train của Thực (R1 Text, R2 SpeechCue) sang ViSEC, chạy QLoRA 4-bit trên Kaggle T4 x2, 5 fold V1, seed 42. **Đo trước 1 fold để ước thời gian** | Hàng Text/SpeechCue của bảng chính | Mô tả giọng có giúp khi đã train không (RQ1)? |
| **C. Phương pháp của mình** | SpeechCue đã trừ thanh (I3/I3-MFA); mô tả theo âm tiết (bản thô và bản đã trừ thanh), dựa trên MFA; InstructERC | Các hàng còn lại | RQ2 |
| **D. Độ vững + đối chứng** | Seed thứ 2–3; bỏ speaker 0; lời chuẩn cho một tập con (VLSP SER, hoặc tự gõ khoảng 300 câu); PSOLA giữ F0 (G2); L1/P0 trên IEMOCAP và trên adapter đã train trên ViSEC | Bảng phụ, hình phân tích | Đủ cho C1–C5 |
| **E. Viết** | Khung Interspeech 4 trang (hoặc ARR) | Bản nháp gửi cô và Thực | Chốt nơi nộp |

**Ước lượng tính toán (cần đo, chưa chắc):**
- Thực train 1 fold IEMOCAP mất 13–40 phút trên A100. Trên T4 với 4-bit có thể chậm hơn vài lần.
- Bảng chính tối thiểu: 6 cấu hình × 5 fold × 2 seed = 60 lần train. Cần đo 1 fold trước khi hứa thời gian.
- Có thể giảm bằng cách: chạy seed 2 chỉ cho các hàng chính; hoặc gộp đánh giá P (TP − TPs) vào cùng lần chạy.

## 6. Việc cụ thể tiếp theo

**Trí:**
1. Đợi P0 và I3 chạy xong, gửi 2 zip cho Claude.
2. **Xin Thực:**
   - notebook train v3 (bản đã chạy ra các adapter này);
   - rows R2 IEMOCAP (có lời), để khỏi phải giải nén file tar 17,7 GB;
   - adapter train lại với seed khác, nếu có.
3. Hỏi cô:
   - A/B;
   - đồng ý định hướng "train trên ViSEC + trừ thanh" không;
   - nộp ở đâu.
4. Gửi Thực tin nhắn L1 (đã soạn), thêm 1 dòng xin notebook v3.

**Claude (khi Trí đồng ý):**
1. Viết `PREREG_ALIGN.md` + script MFA tiếng Việt (chạy thử local trên vài câu, chạy thật trên Kaggle).
2. Khi có notebook v3: viết `src/train/` để train R1/R2 trên ViSEC (dùng chung cho mọi cấu hình), notebook Kaggle, `PREREG_P2.md`.
3. Đọc P0/I3 khi có zip.

## 7. Rủi ro

- **Hiệu giọng tiếng Việt có thể ≈ 0 khi đã train.** Vẫn là kết quả, theo phương án lùi ở mục 4.
- **MFA tiếng Việt** có thể khó cài, hoặc khớp kém với lời ASR. Phương án lùi: căn chỉnh bằng CTC (wav2vec2 tiếng Việt).
- **Tính toán:** 60 lần train trên T4 có thể vượt hạn mức 30 giờ/tuần/tài khoản. Cần đo trước, và có thể phải bớt seed hoặc bớt cấu hình.
- **Giấy phép ViSEC** chưa rõ: phải hỏi trước khi nộp.
- **Trùng hướng:** phải đọc kỹ pitch-fusion ICASSP 2024 và arXiv 2604.01711 trước khi viết phần related work.

## 8. Định hướng Scopus + chia việc 3 tài khoản Kaggle (cập nhật 05/12 tối, sau P0 + I3)

**Trạng thái:** `PROPOSED`. Cô yêu cầu: bài về tiếng Việt, phải được **Scopus index**.

### 8.1 Kết quả P0/I3 thay đổi gì

Chi tiết ở `docs/layers/KET_QUA_P0_I1_I3_2026-12-05.md`. Tóm lại, phần zero-shot đã khép:
- LLM chưa tích hợp giọng hơn phép ghép thẳng;
- hiệu giọng không vững khi bỏ speaker 0;
- I1 không giúp;
- I3 chỉ giúp ở ngoài LLM (+1,10).

→ **Bảng chính phải là train trên ViSEC (giai đoạn B, C).** Phần zero-shot giờ là *phân tích phụ*, mục "Why train?".

### 8.2 Nơi nộp (đã kiểm tra 05/12/2026; phải kiểm lại trên Scopus Sources trước khi nộp)

| Ưu tiên | Nơi nộp | Scopus | Hạn nộp | Ghi chú |
|---|---|---|---|---|
| **1 (mục tiêu chính)** | **Interspeech 2027** (São Paulo, 29/8–2/9/2027) | ISCA ghi Interspeech được index ở Scopus và WoS (trang "About Interspeech") | **09/02/2027** (trang chính thức interspeech2027.org; không ghi múi giờ, coi như AoE) | 4 trang + 1 trang tài liệu tham khảo. Còn khoảng **9 tuần**: kịp nếu tuần này đo được thời gian train |
| 2 (lùi, nếu không kịp hoặc bị từ chối) | O-COCOSDA 2027 | Các kỳ trước được index ở Scopus (2026 vào ISCA Archive, 2024–25 vào IEEE Xplore) | chưa công bố (kỳ 2026 mở CFP khoảng 6/2026) | Hội nghị về dữ liệu tiếng nói châu Á, hợp với ViSEC |
| 2 | SoICT 2027 | kỳ trước ra ACM ICPS (cần kiểm lại Scopus) | chưa công bố; tracker ước khoảng 9/2027 | Hội nghị Việt Nam, có mảng NLP/ứng dụng |
| 2 | KSE / RIVF / MAPR 2027 | kỷ yếu IEEE Xplore thường được index ở Scopus (kiểm từng kỳ) | chưa có CFP 2027 (RIVF'25 có hạn 30/8/2025) | 6 trang IEEE |
| 3 (bản mở rộng sau hội nghị) | Tạp chí Scopus (chọn cùng cô; tra quartile trên Scopus/SJR) | — | không có hạn cứng | Thêm IEEE, nhiều seed, MFA đầy đủ |

- **Đã lỡ:** ACIIDS 2027 (hạn cứng 14/11/2026), ICASSP 2027.
- **Quy tắc:** trước khi nộp, tra tên nơi nộp hoặc ISSN trên Scopus Sources, chụp màn hình lưu vào `docs/venue/`. Không dựa vào tracker.

### 8.3 Phạm vi tối thiểu để kịp Interspeech (09/02/2027)

| Hàng | Điều kiện train | Đánh giá lúc test | Ai chạy |
|---|---|---|---|
| Text-SFT (R1) | T | T | tài khoản 1 |
| SpeechCue (R2) | TP | TP, TPs, T | tài khoản 2 |
| **SpeechCue đã trừ thanh (ours)** | TP-I3 | TP-I3, TPs-I3, T | tài khoản 3 |
| Mô tả mịn / theo âm tiết (ours, nếu MFA kịp) | TP-syl | … | đợt 2 |
| Seed 2 cho 3 hàng trên | | | đợt 2 |

- Mỗi hàng chạy 5 fold V1. Mỗi phiên Kaggle T4 x2 chạy 2 fold song song (mỗi GPU một fold). → Khoảng 3 phiên mỗi hàng.
- **Tuần 1:** mỗi tài khoản chạy **fold 1 trước** để đo thời gian. Tính ngân sách từ số đo này: 30 giờ GPU/tuần/tài khoản, tức 90 giờ/tuần cho 3 tài khoản.
- **Câu chuyện của bài:** RQ1 (giọng có giúp khi đã train không), RQ2 (trừ thanh có giúp không), và phần phân tích (G2 + P0/L1 cho thấy vì sao zero-shot không đủ).

### 8.4 Lịch dự kiến (tuần bắt đầu thứ Hai)

| Tuần | Việc |
|---|---|
| 07/12 | Trí: chạy notebook train fold 1 trên 3 tài khoản → đo thời gian. Claude: đọc kết quả, chỉnh batch/độ dài. Hỏi cô chốt Interspeech |
| 14/12 | 3 hàng × 5 fold (seed 42). Song song: MFA trên Kaggle CPU (PREREG_ALIGN) |
| 21/12 | Seed 2; hàng mô tả mịn/âm tiết nếu MFA đạt; đọc kết quả theo PREREG_P2 |
| 28/12–11/01 | Bảng phụ (bỏ speaker 0, PSOLA G2), hình; nháp 4 trang |
| 11/01–31/01 | Cô và Thực đọc, sửa; kiểm lại Scopus/hạn nộp |
| 09/02 | Nộp Interspeech |

## 9. Sau P2 seed 42 (06/12/2026): hướng đi tiếp

**Trạng thái:** `PROPOSED`. Kết quả ở `docs/layers/KET_QUA_P2_2026-12-06.md`.

### 9.1 Đang ở đâu

- Đã có **bảng chính sơ bộ** trên tiếng Việt: Text 35,2 → SpeechCue 41,0 → đã trừ thanh 41,7 macro-F1 (greedy).
- **RQ1 đã có câu trả lời (sơ bộ): giọng giúp, và vững** (+5,8; bỏ speaker 0 +3,2). Hiệu lớn hơn tiếng Anh nhiều lần (WF1 +7,0 so với +1,5).
- **RQ2: trừ thanh mức câu không khác** (+0,7, CI chứa 0). Khớp G1. Còn mở với căn chỉnh tốt hơn (MFA) và mô tả theo âm tiết.
- Theo bảng đọc của PREREG_P2, câu chuyện của bài là **benchmark + phân tích**, kèm thử mô tả mịn / theo âm tiết.
- Câu chuyện đề xuất cho Interspeech: *"Ở tiếng Việt, lời ASR ngắn mang ít cảm xúc, nên LLM dựa vào mô tả giọng nhiều hơn tiếng Anh nhiều lần. Nhưng mô tả 5 mức của cả câu là nút thắt (P0/I3), và trừ thanh ở mức câu không giúp (G1, P2-c)."*

### 9.2 Việc tiếp, theo thứ tự ưu tiên

| # | Việc | Ai | GPU | Vì sao |
|---|---|---|---|---|
| 1 | **Seed 7** cho T, TP, TPI3 (`notebooks/train_{T,TP,TPI3}_s7_visec_kaggle.ipynb`, mỗi tài khoản 1 cái) | Trí | khoảng 3 giờ mỗi tài khoản | PREREG_P2 bắt buộc; số trong bài = trung bình 2 seed |
| 2 | **Prompt tiếng Việt** (TP-vi): hướng dẫn + mô tả giọng bằng tiếng Việt, cùng đặc trưng | Claude viết, Trí chạy | khoảng 3 giờ × 2 seed | Cô muốn "invest tiếng Việt"; reviewer sẽ hỏi "sao prompt tiếng Anh?" |
| 3 | **I2: mô tả mịn hơn** (nhiều mức hơn, hoặc có thêm hình dạng đường F0 / ngắt nghỉ) | Claude viết, Trí chạy | khoảng 3 giờ × 2 seed | P0a + I3-c cho thấy 5 mức chữ là nút thắt. Đây là ứng viên phương pháp chính |
| 4 | **MFA tiếng Việt** (PREREG_ALIGN) trên Kaggle CPU → I3-MFA + mô tả theo âm tiết (kiểu VowelPrompt) | Claude viết, Trí chạy | CPU | Chỉ cách này mới kiểm đúng được ý "trừ thanh" (RQ2) |
| 5 | **Viết bản nháp 4 trang** (khung, bảng, hình) song song với 2–4 | Claude nháp, Trí sửa, cô và Thực đọc | — | Hạn 09/02/2027 |
| 6 | Hỏi Thực: số IEMOCAP lấy từ sinh chữ hay chấm điểm? Có thể chấm lại cả hai cách trên `preds`/adapter của Thực không? | Trí | — | Để so ViSEC–IEMOCAP cho đúng (mục 5.3 của KET_QUA_P2) |

- Mỗi hàng mới (2, 3, 4) cần một **phụ lục PREREG** viết trước khi chạy: quy tắc so với TP, cả bản đầy đủ lẫn bản bỏ speaker 0.
- **Ngân sách:** mỗi cấu hình × seed tốn khoảng 3 giờ trên một tài khoản; 3 tài khoản chạy được khoảng 25–30 cấu hình × seed mỗi tuần. Đủ cho mục 1–4 trong 2 tuần.

### 9.3 Lịch cập nhật

| Tuần | Việc |
|---|---|
| 07/12 | Seed 7 (3 tài khoản). Claude: TP-vi + I2 + phụ lục PREREG; script MFA |
| 14/12 | Chạy TP-vi, I2 (2 seed); MFA trên Kaggle CPU. Claude: nháp phần phương pháp + bảng |
| 21/12 | Hàng mô tả theo âm tiết / I3-MFA nếu MFA đạt; chốt bảng chính |
| 28/12–31/01 | Viết, hình, phân tích phụ (L1/P0 trên adapter đã train nếu kịp); cô và Thực đọc |
| 09/02 | Nộp Interspeech 2027 |


## 10. Sau khi dừng nhánh âm tiết (07/12/2026): hướng nào còn đáng thử

**Trạng thái:** `PROPOSED`. Bảng trạng thái sống: `docs/TRANG_THAI_PHUONG_PHAP.md`. Hạn chế: `docs/HAN_CHE_BAI.md`.

**Bằng chứng đang chỉ về một chỗ: cách đưa giọng vào LLM bằng chữ là nút thắt.**
- P0a: LLM không hơn ghép thẳng 5 con số.
- I3-c: trừ thanh giúp ở ngoài LLM nhưng không qua được LLM.
- P2B-e: 9 đặc trưng có thông tin mới ngoài LLM (+1,05), nhưng mô tả mịn bằng chữ chỉ +1,83 (CI chứa 0, sơ bộ).
- Trong khi đó, đổi *ngôn ngữ* của prompt sang tiếng Việt lại giúp rõ (TPvi +3,92, sơ bộ).

| Ưu tiên | Hướng | Vì sao đáng thử | Chi phí | Cho bài |
|---|---|---|---|---|
| **1** | **Gộp các hàng đạt: TPvi + TPinit** (prompt tiếng Việt + train tiếp adapter của Thực); thêm I2 nếu seed 7 cho thấy có ích | Hai hàng sơ bộ tốt nhất (+3,9 và +2,2) đến từ hai nguồn khác nhau (ngôn ngữ prompt, khởi tạo). Gộp lại có thể ra cấu hình tốt nhất cho bảng chính | Rất rẻ: cờ đã có (`--lang vi` + `--init_adapter`). 2 seed × 3 giờ | Hàng "ours (best)" |
| **2** | **Đưa thẳng vector giọng vào LLM** (soft prosody tokens): 9 đặc trưng z → MLP nhỏ → k token nhúng đặt trước lời, train cùng LoRA | Mọi bằng chứng nói chữ là nút thắt; đây là cách bỏ qua nút thắt đó. Là đóng góp phương pháp rõ nhất | Vừa: khoảng 1 ngày code + test tí hon; 2 seed × 3 giờ | Phương pháp chính nếu đạt |
| 3 | **Mổ layer trên adapter đã train** (L1 với adapter TP / TPinit / TPvi) | Trả lời RQ3 "sau khi học tiếng Việt, giọng nằm ở đâu", đúng hướng của Thực; dùng lại script L1 | Rẻ: adapter có sẵn ở output Kaggle; khoảng 1 giờ mỗi adapter | Hình phân tích |
| 4 | Sửa thiên lệch nhãn `sad` (đổi từ nhãn cho cùng kiểu tách token, hoặc ràng buộc giải mã) | Greedy mất khoảng 4–5 điểm chỉ vì token | Rẻ nếu chỉ phân tích (đã có 2 cách chấm); 1 run nếu đổi nhãn | Một đoạn phương pháp |
| 5 | Mô hình nền mạnh về tiếng Việt (Qwen2.5-7B / SeaLLM / Vistral) | Reviewer sẽ hỏi; TPvi gợi ý ngôn ngữ quan trọng | 2 seed × 3–4 giờ; phải xem lại khuôn chat/nhãn | Bảng phụ hoặc bản tạp chí |
| 6 | Bộ dữ liệu tiếng Việt thứ hai | Khái quát hoá; giảm phụ thuộc speaker 0 | Phụ thuộc có dữ liệu hay không | Bản tạp chí |

**Khuyên:** làm **1 + 3 ngay** (rẻ, chắc). Làm **2** song song (Claude code + test local trước). 4–6 để cho bản mở rộng sau Interspeech.
- Mỗi hướng cần phụ lục PREREG trước khi chạy.
- 1 và 2 chỉ chạy **sau khi** có seed 7 của TPvi/TPinit, để biết hàng nào thật sự đạt.


## 11. Plan tiếp theo sau lượt 2 (07/12/2026 tối)

**Bảng chính đã chốt** (2 seed, greedy macro-F1):

| T | TP | TPI3 | TPI2 | TPinit | **TPvi** |
|---|---|---|---|---|---|
| 35,8 | 41,9 | 42,2 | 42,1 | 42,7 | **44,5** |

**Câu chuyện của bài (đã có số):**
1. Ở tiếng Việt, giọng giúp LLM nhiều hơn tiếng Anh khoảng 3 lần (WF1 trung bình theo fold +4,9 (ViSEC) so với +1,5 (IEMOCAP); WF1 gộp +7,2 so với +2,5), và vững khi bỏ speaker 0 (+2,3 macro-F1).
2. Thanh điệu: làm phẳng F0 phá lời (G2); trừ thanh ở mức câu không giúp (P2-c); mức âm tiết chưa căn chỉnh được (hạn chế).
3. Viết mô tả giọng bằng chữ là nút thắt: mô tả mịn không giúp (P2B-c) dù đặc trưng có thông tin mới (P2B-e); LLM không hơn ghép thẳng (P0a).
4. Prompt tiếng Việt giúp, chủ yếu nhờ hiểu hướng dẫn (+5,7 cả khi chỉ có lời).
5. Chuyển giao từ adapter tiếng Anh không giúp (P2C-a).

**Lượt 3 (đang chờ chạy):**
- TPV / TV (vector giọng): trả lời ý 3. Nếu TPV có lợi, đây là **đóng góp phương pháp**.
- L3: trả lời RQ3 (hình phân tích).
- TPsp: một đoạn phương pháp về thiên lệch do tách token.
- TPqwen: bảng phụ.

**Song song, không cần GPU (Claude làm ngay khi Trí đồng ý):**
- Nháp bài 4 trang Interspeech: khung, phần phương pháp, bảng chính, related work (cần đọc pitch-fusion ICASSP 2024, arXiv 2604.01711), hạn chế (đã có `HAN_CHE_BAI.md`).
- Hình: sơ đồ hệ thống (từ `pipeline_bai_toan.html`), cột bảng chính, đường L3 theo layer (khi có).

**Sau lượt 3:**
- Nếu TPV có lợi: phụ lục PREREG cho **TPVvi** (vector + prompt tiếng Việt), 2 seed, làm hàng "ours (best)".
- Nếu không: bài là benchmark + phân tích, đóng góp = TPvi + phát hiện "chữ là nút thắt" + G2.
- Chốt bảng, hình; gửi cô và Thực đọc trước khoảng 15/01/2027; nộp 09/02/2027.
