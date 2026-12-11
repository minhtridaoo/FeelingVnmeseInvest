# Đường lối mới (09/12/2026) — bản ngắn để hiểu và báo cáo cô

Chi tiết + nguồn số: `docs/layers/CHAN_DOAN_LOI_2026-12-09.md` (chẩn đoán), `docs/layers/PREREG_P4.md` (quy tắc khoá trước), `results/DIAG/` (bảng, hình).

## 1. Mình đã học được gì (nói thẳng)

1. **Phần lớn "cải tiến" trước đây là sửa lệch giải mã, không phải dùng giọng tốt hơn.** Mô hình hay dồn câu vui/buồn về "trung tính". Chỉ cần một bước hiệu chỉnh rất nhỏ (học 20 tham số trên tập val) là TP lên 41,9 → 46,3. Sau bước đó:
   - prompt tiếng Việt (TPvi) chỉ còn +0,55 so với TP (không khác);
   - nhãn có dấu cách (TPsp) còn 0,00;
   - "chỉ lời + hướng dẫn tiếng Việt +5,7" cũng biến mất.
2. **Nhưng giọng giúp thật, và vững hơn mình tưởng:** sau hiệu chỉnh, giọng thêm **+6,8 điểm**, bỏ speaker 0 vẫn **+4,3** (theo greedy chỉ +2,3). Đúng với cả LLaMA và Qwen.
3. **9 đặc trưng câu (cao độ, cường độ, tốc độ, …) đã được LLM dùng hết.** Viết chúng kiểu nào (mịn hơn, trừ thanh, tiếng Việt, vector) cũng ra khoảng 45–47. Ghép thêm chúng bên ngoài LLM cũng không tăng.
4. **Lỗi còn lại tập trung ở vui và buồn:** khoảng một nửa câu có cảm xúc có lời trông trung tính. Đặc trưng câu chỉ cho biết giọng "mạnh hay yếu" (nên sửa được "giận"), không cho biết "vui hay buồn".
5. **Mô hình nền mạnh tiếng Việt hơn (Qwen2.5) là thứ duy nhất còn đẩy được sau hiệu chỉnh:** +1,3 [+0,4; +3,0].
6. **Nhiễu seed lớn:** hai seed chỉ đoán giống nhau 73–85% số câu. Mọi số "2 seed" thực chất là ensemble 2 mô hình. Hiệu nhỏ hơn khoảng 2 điểm thì không tin được nếu chỉ có 1 seed.

## 2. Vì sao chọn hướng này

**Đường lối mới: "LLM lo phần lời, mô hình âm thanh (SSL) lo phần giọng, ghép muộn có hiệu chỉnh".**
- Nếu muốn tốt hơn 46–47 thì phải **thêm thông tin giọng mới**: 9 con số đã cạn (phát hiện 3), và chỗ còn thiếu là vui/buồn (phát hiện 4).
- Embedding của mô hình âm thanh tự học (wav2vec2 / XLS-R) chứa âm sắc, phổ, nhịp. Đó là loại thông tin có thể tách vui/buồn, thứ 9 con số không có.
- **Rẻ:** không phải train LLM lại. Chỉ cần khoảng 1 giờ GPU để trích embedding; phần còn lại chạy trên máy (CPU) với preds LLM đã có.
- Đã **bác bỏ** (không tốn GPU): viết lại mô tả bằng tiếng Việt tự nhiên / tương đối; TPspvi; bền với ASR (lý do ở CHAN_DOAN mục 9).

## 3. Thử nghiệm nào chứng minh hoặc bác bỏ

Notebook `ssl_visec` (1 tài khoản Kaggle, khoảng 1 giờ) → `ssl_emb.zip` → Claude chạy `src/baselines/ssl_fusion.py` một lần. Quy tắc khoá trước ở PREREG_P4:

| Câu hỏi | Phép đo | "Hiệu quả thật" khi |
|---|---|---|
| **H1 (chính)** Ghép SSL có hơn Qwen đã hiệu chỉnh? | `TPqwen+SSL − TPqwen_cal` | ≥ +1,5 điểm, CI > 0, và bỏ speaker 0 cũng CI > 0 |
| **H1b** Như trên với LLaMA | `TP+SSL − TP_cal` | như trên |
| H2 SSL thay được mô tả chữ không? | `T+SSL − TP_cal` | chỉ đọc theo dấu CI |
| H3–H5 | SSL một mình; F1 vui/buồn; tập lời trung tính | chỉ mô tả |

Bộ lọc trước: SSL một mình ≥ 40, hoặc ghép với TPsp ≥ +1,5 (CI > 0). Không qua thì dừng nhánh phương pháp.

## 4. Nếu thành công: đóng góp mới là gì

- **So với TPvi hiện tại:** TPvi chỉ sửa cách LLM đọc hướng dẫn (lợi mất khi hiệu chỉnh). Hướng mới thêm **thông tin giọng thật** mà kênh chữ không chở được, đo sau khi đã gỡ lệch giải mã.
- **So với đề tài 2 (IEMOCAP, SpeechCueLLM / VowelPrompt):** ở đó giọng chỉ được đưa vào dưới dạng **chữ**. Bài này cho thấy, ở ngôn ngữ thanh điệu:
  - (a) giọng quan trọng hơn khoảng 3 lần;
  - (b) mô tả bằng chữ có trần (khoảng 46–47 với 9 đặc trưng);
  - (c) vượt trần cần kênh âm thanh riêng;
  - (d) so sánh LLM-SER phải báo cả số đã hiệu chỉnh, nếu không sẽ nhầm sửa lệch giải mã với cải tiến.
- **Nếu không thành công,** bài vẫn có 4 điểm trung thực: (d) ở trên; giọng giúp thật và vững (+6,8 / +4,3); trần của mô tả chữ; G2 (làm phẳng F0 phá lời tiếng Việt).

## 5. Lộ trình theo ngày

| Ngày | Việc | Ai |
|---|---|---|
| 10/12 | Báo cáo cô; nói thẳng phát hiện hiệu chỉnh (slide bổ sung trong `docs/SLIDE_BAO_CAO_2026-12-10.pdf`) | Trí |
| 10–11/12 | Chạy `ssl_visec` trên Kaggle (1 tài khoản, khoảng 1 giờ), gửi `ssl_emb.zip` | Trí |
| 11/12 | Chạy `ssl_fusion.py`, đọc theo PREREG_P4, viết `KET_QUA_P4` | Claude |
| 12–14/12 | Nếu H1 qua: thử emotion2vec (tùy chọn, cần kiểm `funasr`); hình vui/buồn. Không qua: chốt khung bài phân tích | Claude, Trí |
| 15–21/12 | Chốt bảng chính (greedy + đã hiệu chỉnh), hình, related work | Trí, Claude |
| 22/12 – 04/01 | Nháp 4 trang | Claude nháp, Trí sửa |
| 05–18/01 | Cô + Thực góp ý | — |
| 09/02/2027 | Nộp Interspeech 2027 | Trí |

## 6. Nói thẳng về khả năng cải thiện
- Với **9 đặc trưng câu**, chỗ để cải thiện gần như **đã hết** (trần khoảng 46–47).
- Lợi của TPvi **chủ yếu nhờ** cách LLM giải mã nhãn khi có hướng dẫn tiếng Việt, **không** nhờ prosody.
- Còn **một** hướng có cơ sở: kênh giọng giàu hơn (SSL). Nó rẻ để kiểm (khoảng 1 giờ GPU). Nếu không qua thì nên định vị bài là **phân tích + cách đo**, không phải phương pháp mới.
