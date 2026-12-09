# Kịch bản báo cáo cô — 10/12/2026 (slide `docs/SLIDE_BAO_CAO_2026-12-10.html` / `.pdf`)

Khoảng 12 phút (1 phút/slide), rồi hỏi đáp. Số nào cũng lấy từ file nguồn ghi ở chân slide.

## Nội dung nên báo cáo (tóm tắt)

**3–5 thông điệp chính:**
1. Giọng giúp LLM ở tiếng Việt khoảng gấp 3 tiếng Anh (+6,0), nhưng phụ thuộc speaker 0 và mô hình nền.
2. Mô tả giọng bằng chữ là kênh tốt nhất; đưa thẳng vector giọng vào thì kém hơn (kết quả âm, đã đăng ký trước).
3. Nút thắt ở cách giải mã: sửa token nhãn cho 46,0 (cao nhất, vững); mổ layer cho thấy giọng có sẵn bên trong.
4. Thanh điệu: làm phẳng F0 phá luôn lời tiếng Việt (G2).
5. Còn thiếu mốc mạnh ngoài LLM; đã có kế hoạch 2 tuần để bổ sung.

**Kết quả mới từ lượt 3:** TV −6,24; TPV −2,79; TPsp +4,15 (sửa lệch "buồn"); L3 không đổi; TPqwen +1,95 (không khác).

**Việc tiếp:** mốc SSL / PhoBERT / ghép muộn; TPspvi; seed 3; nháp bài từ 22/12.

**Xin ý kiến cô:** nơi nộp; khung bài; vai trò Thực + IEMOCAP 4-bit; giấy phép ViSEC; có chạy TPspvi + seed 3.

## Kịch bản từng slide

**Slide 1 — Tiêu đề (30 giây).** "Em báo cáo tiến độ đề tài LLM dùng thông tin giọng cho cảm xúc tiếng Việt. Từ lần trước (07/12), em đã chạy xong lượt 3: đưa vector giọng vào LLM, sửa cách giải mã, mổ layer sau khi train, và thử mô hình nền Qwen2.5."

**Slide 2 — 4 thông điệp (1,5 phút).** Đọc 4 ý. Nhấn: "Ý 1 có cảnh báo: bỏ speaker 0 chỉ còn +2,3, đổi sang Qwen gần 0. Em sẽ nói thẳng điều này trong bài." Kết: "Không có phương pháp mới nào thắng, nên bài sẽ theo hướng benchmark + phân tích."

**Slide 3 — Pipeline (1 phút).** "Câu nói đi hai nhánh: ASR ra lời, Praat ra đặc trưng giọng, rồi viết thành một dòng mô tả. LLaMA-3 có LoRA đọc cả hai và trả nhãn. Em thử biến thể ở đầu vào, ở mô hình và ở đầu ra; các khung bên dưới là các biến thể đó."

**Slide 4 — Dữ liệu, đánh giá (1 phút).** "ViSEC còn 4.999 câu sau làm sạch. Chia 5 fold theo người nói; em đã kiểm lại là không ai nằm ở 2 fold. Điểm yếu: speaker 0 chiếm 44%, nên số nào em cũng báo thêm bản bỏ speaker 0. Mọi kết luận dựa trên trung bình 2 seed, CI bootstrap theo nhóm, và quy tắc viết trước khi chạy."

**Slide 5 — Bảng chính (1,5 phút).** "TP là mốc 41,9. Hàng tô cam là mới ở lượt 3. Hai hàng tốt hơn TP một cách vững: prompt tiếng Việt 44,5 và nhãn có dấu cách 46,0. Vector giọng (TV, TPV) kém hơn. Qwen không khác."

**Slide 6 — Biểu đồ hiệu (1 phút).** "Mỗi thanh là khoảng tin cậy 95% so với TP. Xanh là chắc chắn tốt hơn, đỏ là chắc chắn kém hơn, xám là không khác. Ba hàng xanh: giọng so với chỉ lời, prompt tiếng Việt, nhãn có dấu cách."

**Slide 7 — Vector giọng (1 phút).** "Em đưa 9 đặc trưng giọng qua một mạng nhỏ thành 4 token, đặt thẳng vào LLM. Mô hình có dùng vector (tráo vector thì tụt 12 điểm), nhưng vẫn kém mô tả chữ. Một mình vector còn chỉ ngang mô hình chỉ đọc lời. Theo quy tắc đã đăng ký: với khoảng 2–3,6 nghìn câu train, LLM dùng chữ tốt hơn vector. Vì vậy em không làm tiếp nhánh này."

**Slide 8 — Bẫy giải mã (1,5 phút).** "LLaMA tách chữ 'sad' khác 3 nhãn kia, nên khi sinh chữ nó ít chọn 'buồn'. Chỉ thêm dấu cách vào đích là xoá được lệch: F1 'buồn' từ 23,8 lên 40,2, macro-F1 lên 46,0. Với Qwen có bẫy thứ hai: mặc định nó phạt lặp, kể cả khi greedy, nên chữ 'happy' có sẵn trong prompt bị phạt. Hai bẫy này áp dụng được cho mọi bài dùng LLM nhận cảm xúc. Lưu ý trung thực: lợi của TPsp chủ yếu do giải mã, không phải do dùng giọng tốt hơn."

**Slide 9 — Mổ layer (1 phút).** "Đường xanh là sau train, đường cam là trước train; nét liền là mô tả thật, nét đứt là mô tả tráo. Khoảng cách giữa nét liền và nét đứt là lượng thông tin giọng. Sau train khoảng cách đó không lớn hơn. Kết hợp với L1 (probe hơn đầu ra 6 điểm): thông tin có sẵn bên trong, chỉ mất ở bước sinh nhãn."

**Slide 10 — Trả lời câu hỏi lần trước (1 phút).** Đi nhanh 6 dòng, dừng ở cột "xin cô quyết".

**Slide 11 — Đánh giá thẳng (1 phút).** "Rủi ro lớn nhất: chưa có mốc mạnh ngoài LLM. Một hồi quy logistic trên 9 con số giọng đã được 38,7, hơn LLM chỉ đọc lời (35,8). Reviewer chắc chắn sẽ hỏi LLM thêm được gì. Vì vậy việc ưu tiên số 1 là bổ sung mốc."

**Slide 12 — Kế hoạch (1 phút).** "Hai tuần tới: mốc mạnh (ghép muộn chạy bằng CPU, mô hình âm thanh SSL, PhoBERT), TPspvi có quy tắc khoá trước, seed 3. Tổng khoảng 20–25 giờ GPU trên 3 tài khoản Kaggle. Nháp bài từ 22/12, xin cô và Thực góp ý trong tháng 1." Rồi hỏi các câu ở khung phải.

## Câu cô có thể hỏi và câu trả lời

| Câu hỏi | Trả lời (có nguồn) |
|---|---|
| "Gấp 3 tiếng Anh" có công bằng không? | Cùng công thức, cùng cách tính WF1: +4,90 / +7,21 (ViSEC) so với +1,51 / +2,52 (IEMOCAP). Khác: 4 so với 5 lớp, câu đơn so với có ngữ cảnh, T4 4-bit so với A100. Bài sẽ ghi rõ dùng bộ số nào (`docs/history/BAO_CAO_TIEN_DO_2026-12-07.md` mục 4.2) |
| Bỏ speaker 0 thì còn gì? | TP − T +2,34 [+0,30; +4,22], vẫn > 0. TPvi +1,37, TPsp +2,64 cũng vẫn > 0. Riêng Qwen phần giọng thêm gần 0 (+0,11) |
| Sao không so với mô hình âm thanh? | Đúng là đang thiếu; đó là việc B2 tuần này (emotion2vec, XLS-R trên cùng 5 fold, khoảng 1–2 giờ GPU) |
| 46 macro-F1 có thấp quá không? | Thấp. Bài định vị là phân tích cách LLM dùng giọng, không đua điểm. Sẽ đặt cạnh số đã công bố trên ViSEC (bài ICASSP 2024, cần đọc lại để lấy đúng số và cách chia) |
| TPsp có phải "mẹo" không? | Đúng, đó là sửa giải mã, không phải dùng giọng tốt hơn. Nhưng nó chỉ ra một lỗi đo lường có thật (khoảng cách chấm điểm − sinh chữ 3,7 điểm), làm sai so sánh giữa các bài nếu không sửa |
| Vì sao vector giọng thua? | Dữ liệu train chỉ 2–3,6 nghìn câu / fold; 4 token mới phải học từ đầu, còn chữ thì LLM đã hiểu sẵn. Vector cũng chỉ chở 9 con số câu, giống mô tả chữ |
| Có rò rỉ dữ liệu không? | Đã kiểm: 147 người nói và 145 nhóm, mỗi cái chỉ nằm trong 1 fold; audio trùng đã gộp. Chuẩn hoá z theo người nói và ngưỡng 5 mức không dùng nhãn (`docs/DANH_GIA_TONG_THE_2026-12-09.md` mục 5) |
| 2 seed có đủ không? | Tối thiểu; seed đơn lệch tới ±1,7. Kế hoạch có seed 3 cho các hàng chính (khoảng 9 giờ GPU) |
| Thanh điệu có ảnh hưởng gì tới kết quả LLM? | Trừ thanh (TPI3) không khác; căn chỉnh âm tiết không đạt ngưỡng nên không làm được mức âm tiết. Ảnh hưởng rõ nhất là ở ASR (G2) |
| Mổ layer có ý nghĩa gì cho cải tiến? | Chỉ ra nút thắt ở đầu ra → dẫn thẳng tới sửa giải mã (TPsp). Hướng dự phòng: bơm vector ở layer giữa (rủi ro, chưa làm) |
| Phần của Thực trong bài? | Mốc IEMOCAP, adapter (TPinit) và công thức train là của Thực; đề xuất Thực đồng tác giả, xin cô quyết |
| Khi nào có bản nháp? | Nháp đủ 4 trang khoảng 04/01; xin cô đọc trong 05–18/01 |
