# ROADMAP — hướng tới paper

**Trạng thái:** đề xuất của Trí + Claude (04/12/2026). **Chưa** được cô duyệt; câu hỏi "invest tiếng Việt" là trục chính (A) hay chỉ nhánh phụ (B) vẫn đang chờ hỏi lại cô.

## 1. Câu chuyện của paper (bản nháp)

**Tên tạm:** *"Do LLMs hear the tone? Prosody descriptions for Vietnamese speech emotion recognition"*

1. **Vấn đề:** các phương pháp đưa giọng vào LLM bằng mô tả chữ (SpeechCueLLM, VowelPrompt) được thiết kế cho tiếng Anh. Ở tiếng Việt, F0 vừa mang thanh điệu (nghĩa từ) vừa mang cảm xúc.
2. **Bằng chứng 1 (G2):** phép suy giảm "làm phẳng cao độ", vốn dùng để đo đóng góp của giọng, ở tiếng Việt lại phá luôn lời theo đúng kiểu thanh điệu. Phép đo đóng góp của giọng vì thế bị lẫn.
3. **Bằng chứng 2 (L1):** LLM đọc được mô tả giọng và giữ thông tin qua các layer, nhưng mô tả chỉ chở được 5 mức đặc trưng. Nút thắt nằm ở **đầu vào**, không ở việc mô hình quên.
4. **Giải pháp:** xử lý lại đầu vào, gồm mô tả pitch đã trừ khuôn thanh (I3), vị trí mô tả (I1), mô tả mịn hơn (I2); kèm **LoRA ít** (hạng thấp, chỉ ở các layer đọc ra).
5. **Kết quả cần có:** so với SpeechCueLLM gốc, tăng macro-F1 *và* tăng phần đóng góp của giọng (TP − TPs), với ít tham số train hơn.

## 2. Khẳng định ↔ bằng chứng

| Khẳng định | Bằng chứng hiện có | Còn thiếu |
|---|---|---|
| C1: làm phẳng F0 phá lời tiếng Việt theo thanh điệu | V2 (mạnh) | Đối chứng PSOLA giữ F0; đối chứng tiếng Anh; lời chuẩn thay cho ASR (VLSP?) |
| C2: LLM dùng mô tả giọng, nhưng mô tả là nút thắt | L1 (H1, H3; P ≈ 5 đặc trưng) | P0a ghép thẳng; nhiều adapter/seed; bỏ speaker 0 |
| C3: sửa đầu vào giúp | — | I1, I3, I2 |
| C4: LoRA ít đủ dùng | — | P0b hiệu chỉnh nhãn; P2 |
| C5: khác biệt do tiếng Việt chứ không do chuyển miền | — | P3 (IEMOCAP), thêm một bộ tiếng Việt thứ hai |

## 3. Các mốc

| Mốc | Nội dung | Điều kiện xong |
|---|---|---|
| M1 | P0 + I1 chạy xong, đọc theo PREREG_P0 | Có `p0_results.zip` |
| M2 | I3 + I2 (sửa đầu vào, zero-shot) | Chọn được khuôn tốt nhất |
| M3 | P2: LoRA ít, ít nhất 2 seed, 5 fold | Bảng chính của paper |
| M4 | Các đối chứng: resyn, tiếng Anh (P3), bộ dữ liệu thứ hai | Đủ cho C1 và C5 |
| M5 | Bản nháp paper + hình | Gửi cô và Thực đọc |

## 4. Rủi ro

- **ViSEC:** speaker 0 chiếm 44%; giấy phép chưa rõ (thẻ cc-by-4.0 do người đăng bản sao gắn); lời là ASR.
- **Hiệu giọng nhỏ** (khoảng 3 điểm). Cần nhiều seed và kiểm định cẩn thận.
- **Trùng hướng:** đã có pitch-fusion trên ViSEC (ICASSP 2024) và arXiv 2604.01711 (LLM + đặc trưng âm học cho SER tiếng Việt). Novelty phải dựa vào phần **thanh điệu × mô tả giọng × layer**.
- **Nơi nộp:** chưa chọn. Hạn nộp phải kiểm tra lại, không đoán.
