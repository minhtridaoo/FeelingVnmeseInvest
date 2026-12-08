# ROADMAP — từ kết quả hiện có tới bài nộp (cập nhật 08/12/2026 tối)

ROADMAP cũ (04–07/12, theo các bước zero-shot → LoRA) ở `docs/history/ROADMAP_cu_den_2026-12-08.md`; sơ đồ cũ: `docs/roadmap.html`.

## 1. Bài sẽ nói gì (khung "benchmark + phân tích")

**Tên tạm:** *Do LLMs use prosody descriptions for Vietnamese speech emotion recognition? Tone, decoding and where the bottleneck is.*

| # | Đóng góp | Bằng chứng đã có | Độ chắc |
|---|---|---|---|
| C1 | Benchmark đầu tiên "LLM + mô tả giọng bằng chữ" cho tiếng Việt, đặt cạnh IEMOCAP cùng công thức | TP − T +6,0 (vững); khoảng gấp 3 IEMOCAP; 2 mô hình nền (LLaMA-3, Qwen2.5) | vừa: bỏ speaker 0 chỉ +2,3; với Qwen gần 0 |
| C2 | Thanh điệu làm hỏng phép "tắt giọng" chuẩn: làm phẳng F0 phá lời tiếng Việt (G2) | 14,8% lỗi chỉ đổi thanh, đối chứng 0,13% | mạnh, đặc thù tiếng Việt |
| C3 | Chẩn đoán nút thắt bằng mổ layer: thông tin giọng có trong biểu diễn, mất ở đầu ra | L1 (probe hơn đầu ra +6,2), L3 (train không làm biểu diễn mạnh hơn) | vừa–mạnh |
| C4 | Hai bẫy giải mã + cách sửa: tách token nhãn (`>s`) và phạt lặp mặc định của Qwen | TPsp 46,0 (+4,2, sad +16); khoảng cách chấm điểm − greedy 3,7 → 0 | mạnh, dùng được cho mọi bài LLM-SER |
| C5 | Kết quả âm có kiểm soát: trừ thanh, mô tả mịn, LoRA ít, vector giọng đều không giúp | 2 seed, khoá trước | mạnh (âm) |

## 2. Việc tiếp, theo thứ tự ưu tiên

| Ưu tiên | Việc | Vì sao | Chi phí | Ai |
|---|---|---|---|---|
| **1** | **Mốc chỉ dùng âm thanh (SSL)**: probe tuyến tính / fine-tune nhẹ wav2vec2-XLS-R hoặc emotion2vec trên cùng 5 fold V1 | Reviewer Interspeech chắc chắn hỏi "LLM 46 so với mô hình âm thanh thì sao?". Không có thì dễ bị loại | code 1 buổi; khoảng 2–4 giờ GPU | Claude viết code + PREREG; Trí chạy |
| **2** | **TPspvi** (dấu cách + prompt tiếng Việt), 2 seed, phụ lục `PREREG_P4.md` | Hàng "ours (best)" cho bảng chính; hai cải tiến vững, khác cơ chế nên có thể cộng | khoảng 10 giờ GPU | Trí quyết + chạy |
| 3 | Hình: đường probe theo layer (L1 + L3), G2, ma trận nhầm trước/sau sửa `sad` | Bài 4 trang cần 2–3 hình mạnh | không cần GPU | Claude |
| 4 | Đọc kỹ + định vị: pitch-fusion trên ViSEC (ICASSP 2024), arXiv 2604.01711, SpeechCueLLM, VowelPrompt | Tránh bị nói trùng; lấy số mốc ViSEC đã công bố | 1–2 buổi | Trí + Claude |
| 5 | (nếu kịp) IEMOCAP chạy lại cùng QLoRA 4-bit / T4 | So tiếng Anh công bằng hơn (hiện so với số của Thực trên A100) | khoảng 10 giờ GPU | hỏi Thực |
| 6 | (dự phòng, rủi ro) Bơm vector giọng vào **layer giữa** (khoảng L12) thay vì đầu vào | L1 cho thấy giọng mạnh nhất ở layer giữa; TV/TPV bơm ở đầu vào nên thua | code 1–2 buổi + 10 giờ GPU; cần PREREG | chỉ làm nếu 1–4 xong sớm |

## 3. Lịch tới hạn nộp

| Tuần | Việc |
|---|---|
| 09/12 – 14/12 | PREREG + code mốc SSL; PREREG_P4 TPspvi; chạy cả hai (Kaggle) |
| 15/12 – 21/12 | Đọc kết quả; chốt bảng chính; vẽ hình; đọc related work |
| 22/12 – 04/01 | Nháp đủ 4 trang (Claude nháp, Trí sửa) |
| 05/01 – 18/01 | Cô + Thực đọc, góp ý; sửa |
| 19/01 – 08/02 | Kiểm định dạng ISCA, kiểm lại hạn nộp; bản cuối |
| **09/02/2027** | **Nộp Interspeech 2027** |
| sau đó | Nếu trượt: sửa theo review, nộp SoICT / KSE / RIVF 2027 hoặc tạp chí Scopus |

## 4. Khả năng đăng bài với kết quả hiện tại (đánh giá thẳng)

**Điểm mạnh:**
- Góc mới và hợp Interspeech: ngôn ngữ có thanh điệu × mô tả giọng × LLM. G2 là phát hiện "đẹp", dễ nhớ.
- Quy trình chặt hơn mặt bằng chung: quy tắc khoá trước, 2 seed, CI bootstrap theo nhóm, luôn báo bản bỏ speaker 0, kết quả âm có kiểm soát.
- Có cải tiến dùng được ngay (TPsp, TPvi) và chẩn đoán có cơ chế (layer, giải mã).

**Điểm yếu reviewer sẽ bắt:**
1. **Mức tuyệt đối thấp** (macro-F1 khoảng 46 trên 4 lớp) và **chưa có mốc âm thanh** → rủi ro lớn nhất. Phải có việc ưu tiên 1, và viết bài như phân tích, không như SOTA.
2. **Hiệu ứng giọng mong manh:** bỏ speaker 0 còn +2,3; với Qwen gần 0. Phải nói thẳng và biến thành phát hiện ("lợi của mô tả giọng phụ thuộc người nói và mô hình nền").
3. Các cải tiến (TPvi, TPsp) không đặc thù giọng: lợi đến từ hiểu hướng dẫn / giải mã.
4. Một bộ dữ liệu, lời từ ASR, 2 seed.

**Ước lượng (cảm tính, không phải số liệu):**
- **Interspeech 2027:** có cửa nhưng không chắc. Với kết quả như bây giờ, mình đoán khoảng 1/4–1/3. Nếu thêm mốc SSL + TPspvi + viết tốt theo khung phân tích, khoảng 1/3–1/2.
- **Hội nghị Scopus trong nước / khu vực** (SoICT, KSE, RIVF): khả năng cao ngay với kết quả hiện tại, nhất là khi có mốc SSL.
- **Cách tăng cơ hội rẻ nhất:** (a) mốc SSL; (b) đặt C2 + C4 + C3 lên đầu (đặc thù, có cơ chế), C1 là bối cảnh; (c) cô và Thực đọc trước 18/01.
