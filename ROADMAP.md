# ROADMAP — hướng tới paper

**Trạng thái:** đề xuất của Trí + Claude (04/12/2026). **05/12: định hướng lại** theo `docs/DINH_HUONG_PAPER_2026-12-05.md`. Phần zero-shot (L1/P0/I1/I3) thành phần phân tích; kết quả chính phải là **train trên ViSEC**, so với mốc IEMOCAP của Thực. **Chưa** được cô duyệt; câu hỏi "invest tiếng Việt" là trục chính (A) hay chỉ nhánh phụ (B) vẫn đang chờ hỏi lại cô.

## 0. Sơ đồ (bản trực quan: mở `docs/roadmap.html` trong trình duyệt)

```mermaid
flowchart LR
  subgraph A["1 · Bằng chứng nền ✅"]
    V0[V0 kiểm ViSEC] --> V1[V1a ASR PhoWhisper]
    V1 --> G2["G2 làm phẳng F0 phá lời ✅ mạnh"]
    V1 --> G1["G1 F0 do thanh mang cảm xúc? ❌"]
    V1 --> L1["L1 mổ layer: nút thắt ở đầu vào"]
  end
  subgraph B["2 · Kiểm rẻ + sửa đầu vào 🔶 ĐANG Ở ĐÂY"]
    P0["P0 a–d (a, b, c có số; d chạy lại)"]
    I1[I1 mô tả đặt trước]
    I3[I3 pitch trừ khuôn thanh]
    Q1{"Khuôn nào tốt nhất?<br/>Cần LoRA không?"}
    P0 --> Q1
    I1 --> Q1
    I3 --> Q1
  end
  subgraph C["3 · Giải pháp"]
    I2[I2 mô tả mịn hơn]
    P2["P2 LoRA ít: 5 fold, ≥2 seed, đo TP−TPs"]
    Q2{"Vượt đầu đọc tuyến tính 44,8?"}
    P2 --> Q2
  end
  subgraph D["4 · Đối chứng"]
    PS[PSOLA giữ F0]
    P3[P3 tiếng Anh IEMOCAP]
    D2[VLSP SER]
  end
  L1 --> P0
  L1 --> I1
  L1 --> I3
  Q1 -->|đặc trưng có tin, chữ không chở được| I2
  Q1 --> P2
  I2 --> P2
  Q2 --> PAPER["5 · Paper (M5)"]
  G2 --> PS
  D --> PAPER
```

## 1. Câu chuyện của paper (bản nháp)

**Tên tạm (05/12):** *"Tone or Emotion? Prosody Descriptions for LLM-based Speech Emotion Recognition in a Tonal Language"*

- **RQ1:** khi đã train, mô tả giọng giúp tiếng Việt nhiều như tiếng Anh không? Ở IEMOCAP (Thực): Text 75,87 → SpeechCue 77,38 → VowelPrompt 77,67 WF1.
- **RQ2:** mô tả đã trừ thanh (mức câu và mức âm tiết) có giúp hơn không?
- **RQ3:** probe theo layer cho cả hai ngôn ngữ.

Câu chuyện bản 04/12, giữ làm khung:

1. **Vấn đề:** các phương pháp đưa giọng vào LLM bằng mô tả chữ (SpeechCueLLM, VowelPrompt) được thiết kế cho tiếng Anh. Ở tiếng Việt, F0 vừa mang thanh điệu (nghĩa từ) vừa mang cảm xúc.
2. **Bằng chứng 1 (G2):** phép suy giảm "làm phẳng cao độ", vốn dùng để đo đóng góp của giọng, ở tiếng Việt lại phá luôn lời theo đúng kiểu thanh điệu. Phép đo đóng góp của giọng vì thế bị lẫn.
3. **Bằng chứng 2 (L1):** LLM đọc được mô tả giọng và giữ thông tin qua các layer, nhưng mô tả chỉ chở được 5 mức đặc trưng. Nút thắt nằm ở **đầu vào**, không ở việc mô hình quên.
4. **Giải pháp:** xử lý lại đầu vào, gồm mô tả pitch đã trừ khuôn thanh (I3), vị trí mô tả (I1), mô tả mịn hơn (I2); kèm **LoRA ít** (hạng thấp, chỉ ở các layer đọc ra).
5. **Kết quả cần có:** so với SpeechCueLLM gốc, tăng macro-F1 *và* tăng phần đóng góp của giọng (TP − TPs), với ít tham số train hơn.

## 2. Khẳng định ↔ bằng chứng

| Khẳng định | Bằng chứng hiện có | Còn thiếu |
|---|---|---|
| C1: làm phẳng F0 phá lời tiếng Việt theo thanh điệu | V2 (mạnh) | Đối chứng PSOLA giữ F0; đối chứng tiếng Anh; lời chuẩn thay cho ASR (VLSP?) |
| C2: LLM dùng mô tả giọng, nhưng mô tả là nút thắt | L1 (H1, H3; P ≈ 5 đặc trưng); **P0a: LLM không hơn ghép thẳng (+1,18 @L32)** | **P0d không đứng vững** (bỏ speaker 0: CI > 0 ở 1/3 layer) → ghi "phụ thuộc speaker 0"; nhiều adapter/seed |
| C3: sửa đầu vào giúp | **05/12 (zero-shot):** I1 không giúp (−0,44); I3 giúp ở ngoài LLM (I3-c +1,10) nhưng không giúp trong LLM (I3-a −0,07) | **06/12:** P2-c (I3 khi đã train) không khác; đợt 2 = I2 (9 đặc trưng), TP-vi, I3-CTC (PREREG_P2B) |
| C4: LoRA ít đủ dùng (train tiếp adapter của Thực = TPinit, PREREG_P2C) | **P0b KHÔNG ĐẠT:** hiệu chỉnh lấp 56%, còn +2,49 → có lý do để train thật | P2 (mốc: 42,3 hiệu chỉnh, 44,8 đầu đọc tuyến tính) |
| C5: khác biệt do tiếng Việt chứ không do chuyển miền | Mốc IEMOCAP của Thực (4 phương pháp × 5 fold, cùng công thức) | P3 (L1 trên IEMOCAP); thêm một bộ tiếng Việt thứ hai |
| **C7: vector giọng vào thẳng LLM** (TV/TPV, PREREG_P3) | 07/12: code + kiểm tổng hợp (vector được dùng) | Chạy TV, TPV × 2 seed |
| **C8: sau khi học tiếng Việt, giọng nằm ở đâu** (L3) | 07/12: code + notebook | Chạy l3_TP/TPinit/TPvi |
| **C0: benchmark train trên ViSEC** (bảng chính) | ✅ **07/12, CUỐI (2 seed):** T 35,8 · TP 41,9 · TPI3 42,2 · TPI2 42,1 · TPinit 42,7 · **TPvi 44,5** (+2,6 vững; chỉ lời cũng +5,7); P2-a +6,0 vững; P2-c, P2B-c, P2C-a không khác | Chạy trên 3 tài khoản Kaggle; seed 7; notebook v3 của Thực để khớp lịch lr |
| ~~C6: căn chỉnh âm tiết đủ tốt~~ ⛔ **dừng 07/12** | PhoWhisper 0,007; CTC base 0,041; CTC large 0,025 (ngưỡng 0,10) → không đạt | Ghi vào hạn chế (HAN_CHE_BAI mục 1) |

## 3. Các mốc

| Mốc | Nội dung | Điều kiện xong |
|---|---|---|
| M1 | P0 + I1 chạy xong, đọc theo PREREG_P0 | ✅ **05/12 tối:** xong. P0d không đứng vững, I1 không đạt |
| M2 | I3 + I2 (sửa đầu vào, zero-shot) + **căn chỉnh MFA** | Chọn được khuôn tốt nhất; R²(thanh) của độ dốc F0 tăng rõ khi dùng MFA. **05/12 tối:** I3 xong (chỉ I3-c đạt); MFA chưa làm |
| M3 | **Train trên ViSEC:** Text, SpeechCue, theo âm tiết, InstructERC + bản đã trừ thanh; 5 fold; ≥ 2 seed | Bảng chính của paper (đặt cạnh IEMOCAP). **06/12:** seed 42 xong (T, TP, TPI3); còn seed 7, TP-vi, I2, theo âm tiết (MFA) |
| M4 | Các đối chứng: resyn, tiếng Anh (P3), bộ dữ liệu thứ hai | Đủ cho C1 và C5 |
| M5 | Bản nháp paper + hình | Gửi cô và Thực đọc |

## 4. Rủi ro

- **ViSEC:** speaker 0 chiếm 44%; giấy phép chưa rõ (thẻ cc-by-4.0 do người đăng bản sao gắn); lời là ASR.
- **Hiệu giọng nhỏ** (khoảng 3 điểm). Cần nhiều seed và kiểm định cẩn thận.
- **Trùng hướng:** đã có pitch-fusion trên ViSEC (ICASSP 2024) và arXiv 2604.01711 (LLM + đặc trưng âm học cho SER tiếng Việt). Novelty phải dựa vào phần **thanh điệu × mô tả giọng × layer**.
- **Nơi nộp (05/12, đề xuất):** Interspeech 2027, hạn 09/02/2027, được Scopus index theo ISCA. Lùi: O-COCOSDA / SoICT / KSE / RIVF 2027, rồi tạp chí Scopus. Chi tiết ở DINH_HUONG mục 8. Tra lại trên Scopus Sources trước khi nộp.
- **Thời gian:** còn khoảng 9 tuần. Nếu 1 fold trên T4 lâu hơn khoảng 2 giờ thì bớt cấu hình hoặc bớt seed (DINH_HUONG mục 8.3).
